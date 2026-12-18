# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic INT4/INT8 quantization, LNEM v1 binary packing, C header export,
and bit-exact Python fixed-point reference inference matching loom_embedded.c."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

LOOM_MAGIC = 0x4D454E4C
LOOM_FORMAT_VERSION = 1
QUANT_INT4_PER_ROW = 1
QUANT_INT8_PER_ROW = 2
FLAG_CAUSAL = 1 << 0
FLAG_HAS_INPUT_STEM = 1 << 1

HEADER_FMT = "<I12H4H7I"
assert struct.calcsize(HEADER_FMT) == 64

KSCALE = (2048.0 / 127.0) * 16384.0


def _align4(buf: bytes) -> bytes:
    rem = len(buf) & 3
    return buf if rem == 0 else buf + b"\x00" * (4 - rem)


def _i16_q12(arr: np.ndarray) -> bytes:
    q = np.rint(arr.astype(np.float64) * 4096.0).astype(np.int64)
    q = np.clip(q, -32768, 32767).astype("<i2")
    return _align4(q.tobytes())


def _i32_q12(arr: np.ndarray) -> bytes:
    q = np.rint(arr.astype(np.float64) * 4096.0).astype(np.int64)
    q = np.clip(q, -2147483647, 2147483647).astype("<i4")
    return q.tobytes()


def quantize_linear_per_row(weight: np.ndarray, quant_mode: int) -> tuple[np.ndarray, bytes]:
    """Symmetric per-row quantization to INT4 [-8..+7] (packed 2/byte) or INT8 [-127..+127]."""
    w = weight.astype(np.float64)
    rows, cols = w.shape
    assert cols % 8 == 0, f"cols={cols} must be multiple of 8"
    scales_q14 = np.zeros(rows, dtype="<i4")

    if quant_mode == QUANT_INT4_PER_ROW:
        packed = np.zeros((rows, cols // 2), dtype=np.uint8)
        for r in range(rows):
            peak = float(np.max(np.abs(w[r])))
            step = peak / 7.0 if peak > 1e-12 else 1.0
            q = np.clip(np.rint(w[r] / step), -8, 7).astype(np.int32)
            # Offset by +8 -> [0..15]
            u = (q + 8).astype(np.uint8)
            packed[r] = u[0::2] | (u[1::2] << 4)
            scales_q14[r] = int(round(step * KSCALE))
        return scales_q14, _align4(packed.tobytes())

    if quant_mode == QUANT_INT8_PER_ROW:
        codes = np.zeros((rows, cols), dtype=np.int8)
        for r in range(rows):
            peak = float(np.max(np.abs(w[r])))
            step = peak / 127.0 if peak > 1e-12 else 1.0
            q = np.clip(np.rint(w[r] / step), -127, 127).astype(np.int8)
            codes[r] = q
            scales_q14[r] = int(round(step * KSCALE))
        return scales_q14, _align4(codes.tobytes())

    raise ValueError(f"Unsupported quant_mode={quant_mode}")


def pack_lnem_model(
    state_dict: dict[str, np.ndarray],
    cfg: dict[str, Any],
    quant_mode: int = QUANT_INT4_PER_ROW,
    threshold_float: float = 0.0,
    norm_mean: np.ndarray | None = None,
    norm_std: np.ndarray | None = None,
) -> bytes:
    """Pack numpy state dict into deterministic LNEM v1 binary blob with CRC32."""
    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    d_ff = int(cfg["d_ff"])
    n_layers = int(cfg["n_layers"])
    max_ctx = int(cfg["max_ctx"])
    task_type = int(cfg["task_type"])
    vocab_size = int(cfg.get("vocab_size", 0))
    in_dim = int(cfg.get("in_dim", 0))
    out_dims = list(cfg["out_dims"])
    causal = bool(cfg.get("causal", False))
    rope_theta = float(cfg.get("rope_theta", 100.0))
    has_stem = in_dim > 0

    flags = (FLAG_CAUSAL if causal else 0) | (FLAG_HAS_INPUT_STEM if has_stem else 0)
    parts: list[bytes] = []
    param_count = 0

    if has_stem:
        mean = np.zeros(in_dim, dtype=np.float64) if norm_mean is None else np.asarray(norm_mean, dtype=np.float64)
        std = np.ones(in_dim, dtype=np.float64) if norm_std is None else np.asarray(norm_std, dtype=np.float64)
        inv_std = 1.0 / np.maximum(std, 1e-6)
        parts.append(_i32_q12(mean))
        parts.append(_i32_q12(inv_std))
        sw = state_dict["stem.weight"]
        sb = state_dict["stem.bias"]
        parts.append(_i16_q12(sw))
        parts.append(_i16_q12(sb))
        param_count += sw.size + sb.size
    else:
        emb = state_dict["tokens.weight"]
        parts.append(_i16_q12(emb))
        param_count += emb.size

    for l in range(n_layers):
        an = state_dict[f"layers.{l}.attn_norm.weight"]
        fn = state_dict[f"layers.{l}.ff_norm.weight"]
        parts.append(_i32_q12(an))
        parts.append(_i32_q12(fn))
        param_count += an.size + fn.size
        for name in ("qkv", "out", "gate_up", "down"):
            w = state_dict[f"layers.{l}.{name}.weight"]
            sc, cd = quantize_linear_per_row(w, quant_mode)
            parts.append(sc.tobytes())
            parts.append(cd)
            param_count += w.size

    fnorm = state_dict["norm.weight"]
    parts.append(_i32_q12(fnorm))
    param_count += fnorm.size

    for hi in range(len(out_dims)):
        hw = state_dict[f"heads.{hi}.weight"]
        hb = state_dict[f"heads.{hi}.bias"]
        parts.append(_i16_q12(hw))
        parts.append(_i32_q12(hb))
        param_count += hw.size + hb.size

    payload = b"".join(parts)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    out_dims_4 = (out_dims + [0, 0, 0, 0])[:4]
    thresh_q12 = max(0, int(round(threshold_float * 4096.0)))
    hdr = struct.pack(
        HEADER_FMT,
        LOOM_MAGIC,
        LOOM_FORMAT_VERSION,
        task_type,
        quant_mode,
        flags,
        d_model,
        n_heads,
        d_ff,
        n_layers,
        max_ctx,
        vocab_size,
        in_dim,
        len(out_dims),
        out_dims_4[0],
        out_dims_4[1],
        out_dims_4[2],
        out_dims_4[3],
        int(round(rope_theta * 256.0)),
        thresh_q12,
        len(payload),
        crc,
        param_count,
        0,
        0,
    )
    return hdr + payload


def export_c_array(blob: bytes, symbol: str, header_path: Path, source_path: Path) -> None:
    """Emit aligned C source/header files embedding a LNEM binary blob in flash."""
    header_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(blob).hexdigest()
    header_path.write_text(
        f"/* Auto-generated LNEM v1 model header. SHA-256: {sha} */\n"
        f"#pragma once\n"
        f"#include <stdint.h>\n"
        f"extern const uint32_t {symbol}_size;\n"
        f"extern const uint8_t {symbol}[];\n",
        encoding="utf-8",
        newline="\n",
    )
    lines = [
        f"/* Auto-generated LNEM v1 model weights. SHA-256: {sha} */",
        f'#include "{header_path.name}"',
        f"const uint32_t {symbol}_size = {len(blob)}u;",
        f"const uint8_t __attribute__((aligned(4))) {symbol}[{len(blob)}] = {{",
    ]
    for i in range(0, len(blob), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in blob[i : i + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    source_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# -------------------- Pure-Python Bit-Exact Fixed-Point Reference --------------------

_EXP_LUT = [int(round(math.exp(-i / 32.0) * 16384.0)) for i in range(512)]
_SIG_LUT = [int(round((1.0 / (1.0 + math.exp(-(i - 256.0) / 32.0))) * 4096.0)) for i in range(512)]


def _c_div_trunc(a: int, b: int) -> int:
    # C integer division truncates toward zero
    if a >= 0:
        return a // b
    return -((-a) // b)


def _rmsnorm_q12_ref(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    n = len(x)
    pk = int(np.max(np.abs(x)))
    sh = 0
    if pk > 3072: sh = 2
    if pk > 12288: sh = 4
    if pk > 49152: sh = 6
    if pk > 196608: sh = 8
    v = np.right_shift(x.astype(np.int64), sh)
    s = int(np.sum(v * v))
    mean = min(0x7FFFFFFF, s // n)
    boost = 0
    if mean < 16777216:
        mean <<= 6
        boost = 3
    if mean < 1:
        mean = 1
    r = 1
    tmp = mean
    while tmp > 3:
        tmp >>= 2
        r <<= 1
    for _ in range(6):
        r = (r + mean // r) >> 1
    if r < 1:
        r = 1
    shift_num = 24 - sh + boost
    inv_q12 = 0x7FFFFFFF if shift_num >= 31 else (1 << shift_num) // r
    t = np.right_shift(x.astype(np.int64) * inv_q12, 12)
    return np.right_shift(t * w.astype(np.int64), 12).astype(np.int32)


def _quant_act_i8_ref(x: np.ndarray) -> tuple[np.ndarray, int]:
    pk = int(np.max(np.abs(x)))
    if pk < 1:
        return np.zeros(len(x), dtype=np.int32), 0
    half = pk >> 1
    xq = np.zeros(len(x), dtype=np.int32)
    for i, xv in enumerate(x):
        v = int(xv) * 127
        q = (v + half) // pk if v >= 0 else -((half - v) // pk)
        xq[i] = max(-127, min(127, q))
    return xq, pk


def _matvec_ref(w_int: np.ndarray, scales: np.ndarray, xq: np.ndarray, pk: int) -> np.ndarray:
    if pk == 0:
        return np.zeros(len(scales), dtype=np.int32)
    acc = (w_int.astype(np.int64) @ xq.astype(np.int64))
    mul = np.right_shift(pk * scales.astype(np.int64) + 8192, 14)
    return np.right_shift(acc * mul, 11).astype(np.int32)


class ParsedLNEM:
    """Host parser and bit-exact fixed-point reference evaluator for LNEM v1 blobs."""

    def __init__(self, blob: bytes):
        vals = struct.unpack_from(HEADER_FMT, blob, 0)
        (
            magic, version, task_type, quant_mode, flags,
            d_model, n_heads, d_ff, n_layers, max_ctx, vocab_size, in_dim, n_out_heads,
            od0, od1, od2, od3, rope_theta_q8, threshold_q12, payload_bytes, payload_crc32,
            param_count, _reserved, _reserved2,
        ) = vals
        assert magic == LOOM_MAGIC, "Bad magic"
        assert version == LOOM_FORMAT_VERSION, "Bad version"
        payload = blob[64 : 64 + payload_bytes]
        assert (zlib.crc32(payload) & 0xFFFFFFFF) == payload_crc32, "CRC mismatch"

        self.hdr = dict(
            task_type=task_type, quant_mode=quant_mode, flags=flags,
            d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers,
            max_ctx=max_ctx, vocab_size=vocab_size, in_dim=in_dim,
            n_out_heads=n_out_heads, out_dims=[od0, od1, od2, od3][:n_out_heads],
            rope_theta_q8=rope_theta_q8, threshold_q12=threshold_q12,
            param_count=param_count, blob_bytes=64 + payload_bytes,
        )
        off = 64

        def take_i32(n: int) -> np.ndarray:
            nonlocal off
            arr = np.frombuffer(blob, dtype="<i4", count=n, offset=off).copy()
            off += n * 4
            return arr

        def take_i16_aligned(n: int) -> np.ndarray:
            nonlocal off
            arr = np.frombuffer(blob, dtype="<i2", count=n, offset=off).copy()
            b = n * 2
            off += (b + 3) & ~3
            return arr

        def take_linear(rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
            nonlocal off
            sc = take_i32(rows)
            if quant_mode == QUANT_INT4_PER_ROW:
                cb = rows * (cols // 2)
                raw = np.frombuffer(blob, dtype=np.uint8, count=cb, offset=off).reshape(rows, cols // 2)
                off += (cb + 3) & ~3
                w = np.empty((rows, cols), dtype=np.int32)
                w[:, 0::2] = (raw & 15).astype(np.int32) - 8
                w[:, 1::2] = (raw >> 4).astype(np.int32) - 8
            else:
                cb = rows * cols
                w = np.frombuffer(blob, dtype=np.int8, count=cb, offset=off).reshape(rows, cols).astype(np.int32)
                off += (cb + 3) & ~3
            return sc, w

        self.has_stem = bool(flags & FLAG_HAS_INPUT_STEM)
        self.causal = bool(flags & FLAG_CAUSAL)
        if self.has_stem:
            self.norm_mean = take_i32(in_dim)
            self.norm_inv_std = take_i32(in_dim)
            self.stem_w = take_i16_aligned(d_model * in_dim).reshape(d_model, in_dim).astype(np.int32)
            self.stem_b = take_i16_aligned(d_model).astype(np.int32)
        else:
            self.token_emb = take_i16_aligned(vocab_size * d_model).reshape(vocab_size, d_model).astype(np.int32)

        self.layers = []
        for _ in range(n_layers):
            an = take_i32(d_model)
            fn = take_i32(d_model)
            qkv = take_linear(3 * d_model, d_model)
            out = take_linear(d_model, d_model)
            gu = take_linear(2 * d_ff, d_model)
            dn = take_linear(d_model, d_ff)
            self.layers.append((an, fn, qkv, out, gu, dn))

        self.final_norm = take_i32(d_model)
        self.heads = []
        for od in self.hdr["out_dims"]:
            hw = take_i16_aligned(od * d_model).reshape(od, d_model).astype(np.int32)
            hb = take_i32(od)
            self.heads.append((hw, hb))
        assert off == 64 + payload_bytes

        # Precompute RoPE Q12 tables
        hd = d_model // n_heads
        half_hd = hd // 2
        theta = rope_theta_q8 / 256.0
        self.cos_t = np.zeros((max_ctx, half_hd), dtype=np.int32)
        self.sin_t = np.zeros((max_ctx, half_hd), dtype=np.int32)
        for pos in range(max_ctx):
            for k in range(half_hd):
                fr = theta ** (-(k * 2) / hd)
                self.cos_t[pos, k] = int(round(math.cos(pos * fr) * 4096.0))
                self.sin_t[pos, k] = int(round(math.sin(pos * fr) * 4096.0))

    def _run_layers(self, hidden: np.ndarray) -> np.ndarray:
        seq_len, d = hidden.shape
        nh = self.hdr["n_heads"]
        hd = d // nh
        half_hd = hd // 2
        ff = self.hdr["d_ff"]
        inv_sqrt_hd = int(round((1.0 / math.sqrt(hd)) * 4096.0))
        LIM = 32767 * 4096

        for an, fn, (qkv_s, qkv_w), (out_s, out_w), (gu_s, gu_w), (dn_s, dn_w) in self.layers:
            q_buf = np.zeros((seq_len, d), dtype=np.int32)
            k_buf = np.zeros((seq_len, d), dtype=np.int32)
            v_buf = np.zeros((seq_len, d), dtype=np.int32)
            for t in range(seq_len):
                xn = _rmsnorm_q12_ref(hidden[t], an)
                xq, pk = _quant_act_i8_ref(xn)
                qkv = _matvec_ref(qkv_w, qkv_s, xq, pk)
                qt = qkv[:d].copy()
                kt = qkv[d : 2 * d].copy()
                v_buf[t] = qkv[2 * d : 3 * d]
                c, s = self.cos_t[t], self.sin_t[t]
                for h in range(nh):
                    o = h * hd
                    for i in range(half_hd):
                        q0, q1 = int(qt[o + i]), int(qt[o + i + half_hd])
                        qt[o + i] = (q0 * int(c[i]) - q1 * int(s[i])) >> 12
                        qt[o + i + half_hd] = (q1 * int(c[i]) + q0 * int(s[i])) >> 12
                        k0, k1 = int(kt[o + i]), int(kt[o + i + half_hd])
                        kt[o + i] = (k0 * int(c[i]) - k1 * int(s[i])) >> 12
                        kt[o + i + half_hd] = (k1 * int(c[i]) + k0 * int(s[i])) >> 12
                q_buf[t] = qt
                k_buf[t] = kt

            for t in range(seq_len):
                max_p = (t + 1) if self.causal else seq_len
                qt = q_buf[t]
                attn_out = np.zeros(d, dtype=np.int32)
                for h in range(nh):
                    o = h * hd
                    scores = np.zeros(max_p, dtype=np.int32)
                    m_sc = -1000000000
                    for p in range(max_p):
                        kp = k_buf[p, o : o + hd]
                        dot = int(np.sum(np.right_shift(qt[o : o + hd].astype(np.int64) * kp.astype(np.int64), 12)))
                        sc = (dot * inv_sqrt_hd) >> 12
                        scores[p] = sc
                        if sc > m_sc:
                            m_sc = sc
                    sum_e = 0
                    for p in range(max_p):
                        diff = int(m_sc - scores[p])
                        idx = 0 if diff < 0 else (diff >> 7)
                        ev = 0 if idx >= 512 else _EXP_LUT[idx]
                        scores[p] = ev
                        sum_e += ev
                    if sum_e < 1:
                        sum_e = 1
                    ao = np.zeros(hd, dtype=np.int64)
                    for p in range(max_p):
                        w = (int(scores[p]) << 12) // sum_e
                        if w:
                            ao += np.right_shift(w * v_buf[p, o : o + hd].astype(np.int64), 12)
                    attn_out[o : o + hd] = ao.astype(np.int32)

                xq, pk = _quant_act_i8_ref(attn_out)
                proj = _matvec_ref(out_w, out_s, xq, pk)
                hidden[t] = np.clip(hidden[t].astype(np.int64) + proj.astype(np.int64), -LIM, LIM).astype(np.int32)

                xn = _rmsnorm_q12_ref(hidden[t], fn)
                xq, pk = _quant_act_i8_ref(xn)
                gu = _matvec_ref(gu_w, gu_s, xq, pk)
                act = np.zeros(ff, dtype=np.int32)
                for i in range(ff):
                    gv = int(gu[i])
                    uv = int(gu[ff + i])
                    idx = (gv >> 7) + 256
                    sig = 0 if idx < 0 else (4096 if idx > 511 else _SIG_LUT[idx])
                    silu = (gv * sig) >> 12
                    act[i] = max(-LIM, min(LIM, (silu * uv) >> 12))
                xq, pk = _quant_act_i8_ref(act)
                dn = _matvec_ref(dn_w, dn_s, xq, pk)
                hidden[t] = np.clip(hidden[t].astype(np.int64) + dn.astype(np.int64), -LIM, LIM).astype(np.int32)
        return hidden

    def infer_tokens_classify(self, tokens: list[int]) -> list[np.ndarray]:
        hidden = self.token_emb[tokens].copy()
        hidden = self._run_layers(hidden)
        pooled = np.array([_c_div_trunc(int(np.sum(hidden[:, i].astype(np.int64))), len(tokens)) for i in range(hidden.shape[1])], dtype=np.int32)
        xn = _rmsnorm_q12_ref(pooled, self.final_norm)
        outs = []
        for hw, hb in self.heads:
            logits = hb.astype(np.int64) + np.sum(np.right_shift(xn.astype(np.int64)[None, :] * hw.astype(np.int64), 12), axis=1)
            outs.append(logits.astype(np.int32))
        return outs

    def _embed_series(self, series_q12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seq_len, c_in = series_q12.shape
        d = self.hdr["d_model"]
        CLAMP = 12 * 4096
        LIM = 32767 * 4096
        normed = np.zeros((seq_len, c_in), dtype=np.int32)
        hidden = np.zeros((seq_len, d), dtype=np.int32)
        for t in range(seq_len):
            for c in range(c_in):
                diff = int(series_q12[t, c]) - int(self.norm_mean[c])
                nv = (diff * int(self.norm_inv_std[c])) >> 12
                normed[t, c] = max(-CLAMP, min(CLAMP, nv))
            acc = self.stem_b.astype(np.int64) + np.sum(
                np.right_shift(normed[t].astype(np.int64)[None, :] * self.stem_w.astype(np.int64), 12), axis=1
            )
            hidden[t] = np.clip(acc, -LIM, LIM).astype(np.int32)
        return hidden, normed

    def infer_series_classify(self, series_q12: np.ndarray) -> list[np.ndarray]:
        hidden, _ = self._embed_series(series_q12)
        hidden = self._run_layers(hidden)
        seq_len = len(series_q12)
        pooled = np.array([_c_div_trunc(int(np.sum(hidden[:, i].astype(np.int64))), seq_len) for i in range(hidden.shape[1])], dtype=np.int32)
        xn = _rmsnorm_q12_ref(pooled, self.final_norm)
        outs = []
        for hw, hb in self.heads:
            logits = hb.astype(np.int64) + np.sum(np.right_shift(xn.astype(np.int64)[None, :] * hw.astype(np.int64), 12), axis=1)
            outs.append(logits.astype(np.int32))
        return outs

    def infer_series_anomaly(self, series_q12: np.ndarray) -> tuple[int, int]:
        hidden, normed = self._embed_series(series_q12)
        hidden = self._run_layers(hidden)
        seq_len, c_in = series_q12.shape
        hw, hb = self.heads[0]
        total_sq = 0
        max_step = 0
        count = 0
        for t in range(seq_len - 1):
            xn = _rmsnorm_q12_ref(hidden[t], self.final_norm)
            step_sq = 0
            for c in range(c_in):
                pred = int(hb[c]) + int(np.sum(np.right_shift(xn.astype(np.int64) * hw[c].astype(np.int64), 12)))
                err = pred - int(normed[t + 1, c])
                sq = (err * err) >> 12
                step_sq += sq
                total_sq += sq
                count += 1
            sm = _c_div_trunc(step_sq, c_in)
            if sm > max_step:
                max_step = sm
        return _c_div_trunc(total_sq, count), max_step
