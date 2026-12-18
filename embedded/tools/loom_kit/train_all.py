# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Reproducible multi-seed training, baseline comparison, quantization, LNEM export,
and Host-C bit-exact differential verification for all three Starter Kit examples."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F

from .anomaly_task import (
    evaluate_anomaly_sessions,
    ewma_cusum_scores,
    generate_anomaly_dataset,
    mad_baseline_scores,
    select_val_threshold,
)
from .gesture_task import (
    evaluate_gesture_predictions,
    extract_gesture_features,
    generate_gesture_dataset,
    threshold_rule_predict,
)
from .model import LoomConfig, LoomEmbeddedNet
from .quant_export import (
    QUANT_INT4_PER_ROW,
    QUANT_INT8_PER_ROW,
    ParsedLNEM,
    export_c_array,
    pack_lnem_model,
)
from .rgb_task import (
    BRIGHTNESS_BINS,
    COLORS,
    INTENT_TO_ID,
    INTENTS,
    MAX_CTX as RGB_MAX_CTX,
    MODES,
    VOCAB_SIZE as RGB_VOCAB_SIZE,
    deterministic_grammar_predict,
    evaluate_rgb_predictions,
    generate_rgb_dataset,
    tokenize_command,
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _state_to_numpy(model: nn.Module) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}


# -------------------- Compact Neural Baselines (~90K-100K params) --------------------

class CompactRGBCNN(nn.Module):
    def __init__(self, vocab: int = RGB_VOCAB_SIZE, emb: int = 48, ch: int = 96):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.c1 = nn.Conv1d(emb, ch, kernel_size=3, padding=1)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.c3 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.heads = nn.ModuleList([
            nn.Linear(ch, len(INTENTS)),
            nn.Linear(ch, len(COLORS)),
            nn.Linear(ch, len(BRIGHTNESS_BINS)),
            nn.Linear(ch, len(MODES)),
        ])

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> list[torch.Tensor]:
        h = self.emb(x).transpose(1, 2)
        h = F.gelu(self.c1(h))
        h = F.gelu(self.c2(h))
        h = F.gelu(self.c3(h))
        t = h.shape[2]
        mask = (torch.arange(t, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(1).to(h.dtype)
        p = (h * mask).sum(dim=2) / lengths.unsqueeze(1).clamp(min=1).to(h.dtype)
        return [hd(p) for hd in self.heads]


class CompactAnomalyGRU(nn.Module):
    def __init__(self, in_dim: int = 3, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out)


class CompactGestureCNN(nn.Module):
    def __init__(self, in_dim: int = 3, ch: int = 96, n_classes: int = 5):
        super().__init__()
        self.c1 = nn.Conv1d(in_dim, ch, kernel_size=5, padding=2)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.c3 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.head = nn.Linear(ch, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = F.gelu(self.c1(h))
        h = F.gelu(self.c2(h))
        h = F.gelu(self.c3(h))
        return self.head(h.mean(dim=2))


# -------------------- Host C Differential Verification --------------------

def run_host_c_batch(c_bin: Path, mode: str, model_path: Path, exec_mode: int, lines: list[str]) -> list[dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(lines) + "\n")
        tmp_path = Path(tf.name)
    try:
        res = subprocess.run(
            [str(c_bin), mode, str(model_path), str(exec_mode), str(tmp_path)],
            capture_output=True, text=True, check=True,
        )
        return [json.loads(ln) for ln in res.stdout.splitlines() if ln.strip()]
    finally:
        tmp_path.unlink(missing_ok=True)


# -------------------- Example A: RGB Commands --------------------

def _encode_rgb_rows(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(rows)
    toks = np.zeros((n, RGB_MAX_CTX), dtype=np.int64)
    lens = np.zeros(n, dtype=np.int64)
    yi = np.zeros(n, dtype=np.int64)
    yc = np.zeros(n, dtype=np.int64)
    yb = np.zeros(n, dtype=np.int64)
    ym = np.zeros(n, dtype=np.int64)
    for idx, r in enumerate(rows):
        t = tokenize_command(r["text"], RGB_MAX_CTX)
        toks[idx, : len(t)] = t
        lens[idx] = len(t)
        yi[idx] = r["intent"]
        yc[idx] = r["color"]
        yb[idx] = r["brightness"]
        ym[idx] = r["mode"]
    return toks, lens, yi, yc, yb, ym


def _rgb_logits_to_preds(logits_list: list[np.ndarray], margin_thresh: float) -> list[tuple[int, int, int, int]]:
    unk_id = INTENT_TO_ID["UNKNOWN"]
    il, cl, bl, ml = logits_list
    preds: list[tuple[int, int, int, int]] = []
    for i in range(len(il)):
        order = np.argsort(il[i])
        top1 = int(order[-1])
        margin = float(il[i][order[-1]] - il[i][order[-2]])
        if top1 != unk_id and margin < margin_thresh:
            top1 = unk_id
        preds.append((top1, int(np.argmax(cl[i])), int(np.argmax(bl[i])), int(np.argmax(ml[i]))))
    return preds


def _calibrate_rgb_margin(val_rows: list[dict[str, Any]], val_logits: list[np.ndarray]) -> float:
    """Choose abstention logit margin on validation split ONLY to minimize false activations (<=1%)."""
    best_m = 0.0
    best_score = -1e9
    for m in np.linspace(0.0, 4.0, 41):
        ev = evaluate_rgb_predictions(val_rows, _rgb_logits_to_preds(val_logits, float(m)))
        far = ev["false_activation_rate"]
        acc = ev["supported_exact_match"]
        score = acc - (2.5 * far if far > 0.01 else 0.5 * far)
        if score > best_score:
            best_score = score
            best_m = float(m)
    return best_m


def _eval_torch_rgb(net: nn.Module, toks: np.ndarray, lens: np.ndarray, device: str) -> list[np.ndarray]:
    net.eval()
    outs = [[], [], [], []]
    with torch.no_grad():
        for i in range(0, len(toks), 128):
            bx = torch.as_tensor(toks[i : i + 128], device=device)
            bl = torch.as_tensor(lens[i : i + 128], device=device)
            zs = net(bx, bl)
            for k in range(4):
                outs[k].append(zs[k].cpu().numpy())
    return [np.concatenate(o, axis=0) for o in outs]


def train_and_eval_rgb(
    out_root: Path, c_bin: Path, seeds: list[int], device: str, epochs: int = 35
) -> dict[str, Any]:
    ex_dir = out_root / "examples" / "rgb_commands"
    data_dir = ex_dir / "data"
    bundle = generate_rgb_dataset(seed=202601, out_dir=data_dir)
    splits = bundle["splits"]
    tr_t, tr_l, tr_i, tr_c, tr_b, tr_m = _encode_rgb_rows(splits["train"])
    va_t, va_l, va_i, va_c, va_b, va_m = _encode_rgb_rows(splits["val"])
    te_t, te_l, _, _, _, _ = _encode_rgb_rows(splits["test"])
    ch_t, ch_l, _, _, _, _ = _encode_rgb_rows(splits["challenge"])

    # 1. Deterministic command grammar baseline
    gram_test = evaluate_rgb_predictions(splits["test"], [deterministic_grammar_predict(r["text"]) for r in splits["test"]])
    gram_chal = evaluate_rgb_predictions(splits["challenge"], [deterministic_grammar_predict(r["text"]) for r in splits["challenge"]])

    # 2. Classical TF-IDF char n-gram + LogisticRegression baseline
    t0 = time.monotonic()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, lowercase=True)
    Xtr = vec.fit_transform([r["text"] for r in splits["train"]])
    Xva = vec.transform([r["text"] for r in splits["val"]])
    Xte = vec.transform([r["text"] for r in splits["test"]])
    Xch = vec.transform([r["text"] for r in splits["challenge"]])

    clf_i = LogisticRegression(max_iter=600, C=4.0).fit(Xtr, tr_i)
    m_col = tr_i == INTENT_TO_ID["SET_COLOR"]
    m_bri = tr_i == INTENT_TO_ID["SET_BRIGHTNESS"]
    m_mod = tr_i == INTENT_TO_ID["SET_MODE"]
    clf_c = LogisticRegression(max_iter=600, C=4.0).fit(Xtr[m_col], tr_c[m_col])
    clf_b = LogisticRegression(max_iter=600, C=4.0).fit(Xtr[m_bri], tr_b[m_bri])
    clf_m = LogisticRegression(max_iter=600, C=4.0).fit(Xtr[m_mod], tr_m[m_mod])
    tfidf_train_s = round(time.monotonic() - t0, 3)

    def _tfidf_pred(Xm):
        pi = clf_i.predict(Xm)
        probs = clf_i.predict_proba(Xm)
        pc = clf_c.predict(Xm)
        pb = clf_b.predict(Xm)
        pm = clf_m.predict(Xm)
        out = []
        for k in range(len(pi)):
            intent_k = int(pi[k])
            if intent_k != INTENT_TO_ID["UNKNOWN"] and float(np.max(probs[k])) < 0.65:
                intent_k = INTENT_TO_ID["UNKNOWN"]
            out.append((intent_k, int(pc[k]), int(pb[k]), int(pm[k])))
        return out

    tfidf_test = evaluate_rgb_predictions(splits["test"], _tfidf_pred(Xte))
    tfidf_chal = evaluate_rgb_predictions(splits["challenge"], _tfidf_pred(Xch))

    # 3. Compact 1D-CNN neural baseline (single matched seed=seeds[0])
    torch.manual_seed(seeds[0])
    cnn = CompactRGBCNN().to(device)
    cnn_params = sum(p.numel() for p in cnn.parameters())
    opt_c = torch.optim.AdamW(cnn.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.monotonic()
    for ep in range(epochs):
        cnn.train()
        perm = torch.randperm(len(tr_t))
        for j in range(0, len(tr_t), 128):
            idx = perm[j : j + 128].numpy()
            bx = torch.as_tensor(tr_t[idx], device=device)
            bl = torch.as_tensor(tr_l[idx], device=device)
            yi = torch.as_tensor(tr_i[idx], device=device)
            yc = torch.as_tensor(tr_c[idx], device=device)
            yb = torch.as_tensor(tr_b[idx], device=device)
            ym = torch.as_tensor(tr_m[idx], device=device)
            zi, zc, zb, zm = cnn(bx, bl)
            loss = F.cross_entropy(zi, yi)
            mc = yi == INTENT_TO_ID["SET_COLOR"]
            mb = yi == INTENT_TO_ID["SET_BRIGHTNESS"]
            mm = yi == INTENT_TO_ID["SET_MODE"]
            if mc.any(): loss = loss + F.cross_entropy(zc[mc], yc[mc])
            if mb.any(): loss = loss + F.cross_entropy(zb[mb], yb[mb])
            if mm.any(): loss = loss + F.cross_entropy(zm[mm], ym[mm])
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            opt_c.step()
    cnn_train_s = round(time.monotonic() - t0, 3)
    cnn_val_l = _eval_torch_rgb(cnn, va_t, va_l, device)
    cnn_margin = _calibrate_rgb_margin(splits["val"], cnn_val_l)
    cnn_test = evaluate_rgb_predictions(splits["test"], _rgb_logits_to_preds(_eval_torch_rgb(cnn, te_t, te_l, device), cnn_margin))
    cnn_chal = evaluate_rgb_predictions(splits["challenge"], _rgb_logits_to_preds(_eval_torch_rgb(cnn, ch_t, ch_l, device), cnn_margin))

    # 4. LoomNano 100K Transformer across 3 matched seeds
    cfg = LoomConfig(
        task_type=1, d_model=64, n_heads=4, d_ff=80, n_layers=3,
        max_ctx=RGB_MAX_CTX, vocab_size=RGB_VOCAB_SIZE,
        out_dims=(len(INTENTS), len(COLORS), len(BRIGHTNESS_BINS), len(MODES)),
        causal=False, rope_theta=100.0, dropout=0.05,
    )
    seed_runs = []
    best_seed_idx = 0
    best_val_exact = -1.0
    best_state = None
    best_margin = 0.0

    for si, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = LoomEmbeddedNet(cfg).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=4e-3, betas=(0.9, 0.95), weight_decay=0.01)
        bs = 64
        total_steps = epochs * math.ceil(len(tr_t) / bs)
        step = 0
        t0 = time.monotonic()
        best_va_score = -1e9
        best_sd = None
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(tr_t))
            for j in range(0, len(tr_t), bs):
                step += 1
                lr = 4e-3 * min(1.0, step / 100.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
                opt.param_groups[0]["lr"] = lr
                idx = perm[j : j + bs].numpy()
                bx = torch.as_tensor(tr_t[idx], device=device)
                bl = torch.as_tensor(tr_l[idx], device=device)
                yi = torch.as_tensor(tr_i[idx], device=device)
                yc = torch.as_tensor(tr_c[idx], device=device)
                yb = torch.as_tensor(tr_b[idx], device=device)
                ym = torch.as_tensor(tr_m[idx], device=device)
                zi, zc, zb, zm = net(bx, bl)
                iw = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.8], device=device)
                loss = F.cross_entropy(zi, yi, weight=iw)
                mc = yi == INTENT_TO_ID["SET_COLOR"]
                mb = yi == INTENT_TO_ID["SET_BRIGHTNESS"]
                mm = yi == INTENT_TO_ID["SET_MODE"]
                if mc.any(): loss = loss + F.cross_entropy(zc[mc], yc[mc])
                if mb.any(): loss = loss + F.cross_entropy(zb[mb], yb[mb])
                if mm.any(): loss = loss + F.cross_entropy(zm[mm], ym[mm])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                vl = _eval_torch_rgb(net, va_t, va_l, device)
                vev = evaluate_rgb_predictions(splits["val"], _rgb_logits_to_preds(vl, 0.0))
                vsc = vev["supported_exact_match"] - 1.5 * vev["false_activation_rate"]
                if vsc > best_va_score:
                    best_va_score = vsc
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        train_s = round(time.monotonic() - t0, 3)
        net.load_state_dict(best_sd)
        val_l = _eval_torch_rgb(net, va_t, va_l, device)
        margin = _calibrate_rgb_margin(splits["val"], val_l)
        val_ev = evaluate_rgb_predictions(splits["val"], _rgb_logits_to_preds(val_l, margin))
        test_ev = evaluate_rgb_predictions(splits["test"], _rgb_logits_to_preds(_eval_torch_rgb(net, te_t, te_l, device), margin))
        chal_ev = evaluate_rgb_predictions(splits["challenge"], _rgb_logits_to_preds(_eval_torch_rgb(net, ch_t, ch_l, device), margin))
        seed_runs.append({
            "seed": seed,
            "steps": total_steps,
            "train_s": train_s,
            "param_count": net.param_count(),
            "margin": round(margin, 3),
            "val": val_ev,
            "test_fp32": test_ev,
            "challenge_fp32": chal_ev,
        })
        print(f"  [RGB seed={seed}] {train_s}s | val_exact={val_ev['supported_exact_match']:.4f} | test_exact={test_ev['supported_exact_match']:.4f} | chal_exact={chal_ev['supported_exact_match']:.4f} | far={chal_ev['false_activation_rate']:.4f}", flush=True)
        if val_ev["supported_exact_match"] > best_val_exact:
            best_val_exact = val_ev["supported_exact_match"]
            best_seed_idx = si
            best_state = _state_to_numpy(net)
            best_margin = margin

    # Export selected best-validation model in FP32 SafeTensors, INT4 LNEM, and INT8 LNEM
    model_dir = ex_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.from_numpy(v) for k, v in best_state.items()}, model_dir / "rgb_fp32.safetensors")

    cfg_dict = {
        "task_type": 1, "d_model": 64, "n_heads": 4, "d_ff": 80, "n_layers": 3,
        "max_ctx": RGB_MAX_CTX, "vocab_size": RGB_VOCAB_SIZE, "in_dim": 0,
        "out_dims": [len(INTENTS), len(COLORS), len(BRIGHTNESS_BINS), len(MODES)],
        "causal": False, "rope_theta": 100.0,
    }
    quant_reports: dict[str, Any] = {}
    for qname, qmode in (("int4", QUANT_INT4_PER_ROW), ("int8", QUANT_INT8_PER_ROW)):
        blob = pack_lnem_model(best_state, cfg_dict, quant_mode=qmode, threshold_float=best_margin)
        blob_path = model_dir / f"rgb_{qname}.lnem"
        blob_path.write_bytes(blob)
        export_c_array(blob, f"w_rgb_{qname}", ex_dir / "firmware" / f"weights_rgb_{qname}.h", ex_dir / "firmware" / f"weights_rgb_{qname}.c")

        # Host C evaluation on full test & challenge sets + bit-exact Python reference parity check on 25 samples
        parsed = ParsedLNEM(blob)
        margin_q12 = parsed.hdr["threshold_q12"]
        test_lines = [",".join(str(x) for x in tokenize_command(r["text"], RGB_MAX_CTX)) for r in splits["test"]]
        chal_lines = [",".join(str(x) for x in tokenize_command(r["text"], RGB_MAX_CTX)) for r in splits["challenge"]]
        c_test_out = run_host_c_batch(c_bin, "batch_tokens", blob_path, 1, test_lines)
        c_chal_out = run_host_c_batch(c_bin, "batch_tokens", blob_path, 1, chal_lines)

        # Bit-exact parity check vs Python ParsedLNEM on first 25 challenge utterances
        parity_diffs = 0
        for idx in range(min(25, len(splits["challenge"]))):
            toks = tokenize_command(splits["challenge"][idx]["text"], RGB_MAX_CTX)
            py_logits = parsed.infer_tokens_classify(toks)
            c_logits = c_chal_out[idx]["logits"]
            for hi in range(4):
                if py_logits[hi].tolist() != c_logits[hi]:
                    parity_diffs += 1
        assert parity_diffs == 0, f"RGB {qname} host C vs Python parity mismatch: {parity_diffs}"

        def _c_to_preds(c_outs):
            unk_id = INTENT_TO_ID["UNKNOWN"]
            out = []
            for r in c_outs:
                pi = int(r["pred"][0])
                if pi != unk_id and int(r["margin"][0]) < margin_q12:
                    pi = unk_id
                out.append((pi, int(r["pred"][1]), int(r["pred"][2]), int(r["pred"][3])))
            return out

        quant_reports[qname] = {
            "blob_bytes": len(blob),
            "sha256": _sha256_bytes(blob),
            "py_vs_c_parity_diffs": parity_diffs,
            "test_host_c": evaluate_rgb_predictions(splits["test"], _c_to_preds(c_test_out)),
            "challenge_host_c": evaluate_rgb_predictions(splits["challenge"], _c_to_preds(c_chal_out)),
            "max_sat_clamps": max(r["sat"] for r in c_test_out + c_chal_out),
        }

    # Save frozen golden evaluation vectors for on-device RP2350 verification
    golden = []
    for r in splits["challenge"]:
        golden.append({
            "text": r["text"],
            "tokens": tokenize_command(r["text"], RGB_MAX_CTX),
            "intent": r["intent"], "color": r["color"], "brightness": r["brightness"], "mode": r["mode"],
        })
    (data_dir / "rgb_golden_challenge.json").write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")

    report = {
        "example": "A_rgb_commands",
        "dataset_sha256": bundle["sha256"],
        "split_counts": {k: len(v) for k, v in splits.items()},
        "selected_seed": seeds[best_seed_idx],
        "selected_margin": round(best_margin, 3),
        "param_count": seed_runs[best_seed_idx]["param_count"],
        "loomnano_seeds": seed_runs,
        "loomnano_quantized": quant_reports,
        "baselines": {
            "deterministic_grammar": {"test": gram_test, "challenge": gram_chal},
            "tfidf_logreg": {"train_s": tfidf_train_s, "test": tfidf_test, "challenge": tfidf_chal},
            "compact_1d_cnn": {"param_count": cnn_params, "train_s": cnn_train_s, "test": cnn_test, "challenge": cnn_chal},
        },
    }
    (ex_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# -------------------- Example B: Sensor Anomaly Detection --------------------

def _eval_torch_anomaly(net: nn.Module, x_norm: np.ndarray, device: str, is_gru: bool = False) -> np.ndarray:
    net.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(x_norm), 128):
            bx = torch.as_tensor(x_norm[i : i + 128], device=device)
            pred = net(bx) if is_gru else net(bx)[0]
            # Next-step forecast error: pred[:, :-1] vs bx[:, 1:]
            err = (pred[:, :-1, :] - bx[:, 1:, :]) ** 2
            scores.append(err.mean(dim=(1, 2)).cpu().numpy())
    return np.concatenate(scores, axis=0)


def train_and_eval_anomaly(
    out_root: Path, c_bin: Path, seeds: list[int], device: str, epochs: int = 35
) -> dict[str, Any]:
    ex_dir = out_root / "examples" / "sensor_anomaly"
    data_dir = ex_dir / "data"
    ds = generate_anomaly_dataset(seed=202602, out_dir=data_dir)
    mean, std = ds["mean"], ds["std"]
    tr_x = ((ds["train_x"] - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    val_x_raw = np.concatenate([s["windows"] for s in ds["val_sessions"]], axis=0)
    val_y = np.concatenate([s["labels"] for s in ds["val_sessions"]], axis=0)
    val_x = ((val_x_raw - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    test_x_raw = np.concatenate([s["windows"] for s in ds["test_sessions"]], axis=0)
    test_x = ((test_x_raw - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    # 1. MAD statistical threshold baseline
    mad_val = mad_baseline_scores(ds["train_x"], val_x_raw)
    mad_thr = select_val_threshold(mad_val, val_y)
    mad_test = evaluate_anomaly_sessions(ds["test_sessions"], mad_baseline_scores(ds["train_x"], test_x_raw), mad_thr)

    # 2. EWMA + CUSUM baseline
    ew_val = ewma_cusum_scores(ds["train_x"], val_x_raw)
    ew_thr = select_val_threshold(ew_val, val_y)
    ew_test = evaluate_anomaly_sessions(ds["test_sessions"], ewma_cusum_scores(ds["train_x"], test_x_raw), ew_thr)

    # 3. Compact GRU forecaster baseline
    torch.manual_seed(seeds[0])
    gru = CompactAnomalyGRU(in_dim=3, hidden=112).to(device)
    gru_params = sum(p.numel() for p in gru.parameters())
    opt_g = torch.optim.AdamW(gru.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.monotonic()
    for _ in range(epochs):
        gru.train()
        perm = torch.randperm(len(tr_x))
        for j in range(0, len(tr_x), 64):
            bx = torch.as_tensor(tr_x[perm[j : j + 64].numpy()], device=device)
            pred = gru(bx)
            loss = F.mse_loss(pred[:, :-1, :], bx[:, 1:, :])
            opt_g.zero_grad(set_to_none=True)
            loss.backward()
            opt_g.step()
    gru_train_s = round(time.monotonic() - t0, 3)
    gru_thr = select_val_threshold(_eval_torch_anomaly(gru, val_x, device, is_gru=True), val_y)
    gru_test = evaluate_anomaly_sessions(ds["test_sessions"], _eval_torch_anomaly(gru, test_x, device, is_gru=True), gru_thr)

    # 4. LoomNano 100K Causal Forecaster across 3 matched seeds
    cfg = LoomConfig(
        task_type=2, d_model=64, n_heads=4, d_ff=80, n_layers=3,
        max_ctx=32, vocab_size=0, in_dim=3, out_dims=(3,),
        causal=True, rope_theta=100.0, dropout=0.05,
    )
    seed_runs = []
    best_seed_idx = 0
    best_val_auroc = -1.0
    best_state = None
    best_thr = 0.0

    for si, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = LoomEmbeddedNet(cfg).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.02)
        total_steps = epochs * math.ceil(len(tr_x) / 64)
        step = 0
        t0 = time.monotonic()
        best_vloss = 1e9
        best_sd = None
        val_norm_only = val_x[val_y == 0]
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(tr_x))
            for j in range(0, len(tr_x), 64):
                step += 1
                lr = 3e-3 * min(1.0, step / 60.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
                opt.param_groups[0]["lr"] = lr
                bx = torch.as_tensor(tr_x[perm[j : j + 64].numpy()], device=device)
                pred = net(bx)[0]
                loss = F.mse_loss(pred[:, :-1, :], bx[:, 1:, :])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                vloss = float(np.mean(_eval_torch_anomaly(net, val_norm_only, device)))
                if vloss < best_vloss:
                    best_vloss = vloss
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        train_s = round(time.monotonic() - t0, 3)
        net.load_state_dict(best_sd)
        val_sc = _eval_torch_anomaly(net, val_x, device)
        thr = select_val_threshold(val_sc, val_y)
        val_ev = evaluate_anomaly_sessions(ds["val_sessions"], val_sc, thr)
        test_ev = evaluate_anomaly_sessions(ds["test_sessions"], _eval_torch_anomaly(net, test_x, device), thr)
        seed_runs.append({
            "seed": seed, "steps": total_steps, "train_s": train_s,
            "param_count": net.param_count(), "val": val_ev, "test_fp32": test_ev,
        })
        print(f"  [ANOM seed={seed}] {train_s}s | val_auroc={val_ev['auroc']:.4f} | test_auroc={test_ev['auroc']:.4f} | ev_recall={test_ev['event_recall_count']} | fpr={test_ev['normal_fpr']:.4f}", flush=True)
        if val_ev["auroc"] > best_val_auroc:
            best_val_auroc = val_ev["auroc"]
            best_seed_idx = si
            best_state = _state_to_numpy(net)
            best_thr = thr

    model_dir = ex_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.from_numpy(v) for k, v in best_state.items()}, model_dir / "anomaly_fp32.safetensors")

    cfg_dict = {
        "task_type": 2, "d_model": 64, "n_heads": 4, "d_ff": 80, "n_layers": 3,
        "max_ctx": 32, "vocab_size": 0, "in_dim": 3, "out_dims": [3],
        "causal": True, "rope_theta": 100.0,
    }

    def _windows_to_q12_lines(wins: np.ndarray) -> list[str]:
        q = np.rint(wins * 4096.0).astype(np.int32)
        return [",".join(str(int(v)) for v in row.reshape(-1)) for row in q]

    val_lines = _windows_to_q12_lines(val_x_raw)
    test_lines = _windows_to_q12_lines(test_x_raw)

    quant_reports: dict[str, Any] = {}
    for qname, qmode in (("int4", QUANT_INT4_PER_ROW), ("int8", QUANT_INT8_PER_ROW)):
        # Initial pack to evaluate validation scores in quantized arithmetic, then calibrate threshold on val ONLY
        tmp_blob = pack_lnem_model(best_state, cfg_dict, quant_mode=qmode, threshold_float=best_thr, norm_mean=mean, norm_std=std)
        blob_path = model_dir / f"anomaly_{qname}.lnem"
        blob_path.write_bytes(tmp_blob)
        c_val = run_host_c_batch(c_bin, "batch_anomaly", blob_path, 1, val_lines)
        q_val_scores = np.array([r["mse_q12"] / 4096.0 for r in c_val], dtype=np.float64)
        q_thr = select_val_threshold(q_val_scores, val_y)

        # Repack with exact validation-calibrated quantized threshold
        blob = pack_lnem_model(best_state, cfg_dict, quant_mode=qmode, threshold_float=q_thr, norm_mean=mean, norm_std=std)
        blob_path.write_bytes(blob)
        export_c_array(blob, f"w_anomaly_{qname}", ex_dir / "firmware" / f"weights_anomaly_{qname}.h", ex_dir / "firmware" / f"weights_anomaly_{qname}.c")

        c_test = run_host_c_batch(c_bin, "batch_anomaly", blob_path, 1, test_lines)
        q_test_scores = np.array([r["mse_q12"] / 4096.0 for r in c_test], dtype=np.float64)

        # Bit-exact parity check vs Python ParsedLNEM on 20 test windows
        parsed = ParsedLNEM(blob)
        parity_diffs = 0
        test_q12 = np.rint(test_x_raw * 4096.0).astype(np.int32)
        for idx in range(min(20, len(test_q12))):
            py_mse, py_max = parsed.infer_series_anomaly(test_q12[idx])
            if py_mse != c_test[idx]["mse_q12"] or py_max != c_test[idx]["max_step_q12"]:
                parity_diffs += 1
        assert parity_diffs == 0, f"Anomaly {qname} host C vs Python parity mismatch: {parity_diffs}"

        quant_reports[qname] = {
            "blob_bytes": len(blob),
            "sha256": _sha256_bytes(blob),
            "calibrated_threshold": round(q_thr, 5),
            "py_vs_c_parity_diffs": parity_diffs,
            "test_host_c": evaluate_anomaly_sessions(ds["test_sessions"], q_test_scores, q_thr),
            "max_sat_clamps": max(r["sat"] for r in c_test),
        }

    # Save 120 frozen replay windows (60 normal + 15 each of 4 anomaly types) for physical RP2350 replay
    replay_items = []
    per_kind_cap = {"normal": 60, "spike": 15, "drift": 15, "flatline": 15, "pattern_shift": 15}
    counts = {k: 0 for k in per_kind_cap}
    for s in ds["test_sessions"]:
        k = s["kind"]
        for wi in range(len(s["windows"])):
            if counts[k] >= per_kind_cap[k]:
                break
            if k != "normal" and int(s["labels"][wi]) != 1:
                continue
            q12 = np.rint(s["windows"][wi] * 4096.0).astype(np.int32).reshape(-1).tolist()
            replay_items.append({"kind": k, "label": int(s["labels"][wi]), "q12": q12})
            counts[k] += 1
    (data_dir / "anomaly_replay_120.json").write_text(json.dumps(replay_items) + "\n", encoding="utf-8")

    report = {
        "example": "B_sensor_anomaly",
        "dataset_meta": ds["meta"],
        "selected_seed": seeds[best_seed_idx],
        "param_count": seed_runs[best_seed_idx]["param_count"],
        "loomnano_seeds": seed_runs,
        "loomnano_quantized": quant_reports,
        "baselines": {
            "mad_stat_threshold": mad_test,
            "ewma_cusum": ew_test,
            "compact_gru": {"param_count": gru_params, "train_s": gru_train_s, "test": gru_test},
        },
    }
    (ex_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# -------------------- Example C: Trainable Gesture Controller --------------------

def _eval_torch_gesture(net: nn.Module, x_norm: np.ndarray, device: str, is_cnn: bool = False) -> np.ndarray:
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_norm), 128):
            bx = torch.as_tensor(x_norm[i : i + 128], device=device)
            z = net(bx) if is_cnn else net(bx)[0]
            outs.append(z.cpu().numpy())
    return np.concatenate(outs, axis=0)


def _gesture_logits_to_preds(logits: np.ndarray, margin_thresh: float) -> np.ndarray:
    preds = np.zeros(len(logits), dtype=np.int32)
    for i, row in enumerate(logits):
        order = np.argsort(row)
        top1 = int(order[-1])
        margin = float(row[order[-1]] - row[order[-2]])
        if top1 != 0 and margin < margin_thresh:
            top1 = 0
        preds[i] = top1
    return preds


def _calibrate_gesture_margin(val_y: np.ndarray, val_logits: np.ndarray, classes: list[str]) -> float:
    best_m = 0.0
    best_sc = -1e9
    for m in np.linspace(0.0, 5.0, 51):
        ev = evaluate_gesture_predictions(val_y, _gesture_logits_to_preds(val_logits, float(m)), classes)
        sc = ev["macro_f1"] + 0.35 * ev["unknown_rejection_rate"]
        if sc > best_sc:
            best_sc = sc
            best_m = float(m)
    return best_m


def train_and_eval_gesture(
    out_root: Path, c_bin: Path, seeds: list[int], device: str, epochs: int = 35
) -> dict[str, Any]:
    ex_dir = out_root / "examples" / "gesture_controller"
    data_dir = ex_dir / "data"
    ds = generate_gesture_dataset(seed=202603, include_wave=False, out_dir=data_dir)
    classes = ds["classes"]
    mean, std = ds["mean"], ds["std"]
    tr_x = ((ds["train_x"] - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    va_x = ((ds["val_x"] - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    te_x = ((ds["test_x"] - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    # 1. Threshold / feature rules baseline
    rule_test = evaluate_gesture_predictions(ds["test_y"], threshold_rule_predict(ds["test_x"]), classes)

    # 2. Classical Random Forest on 18 IMU features
    t0 = time.monotonic()
    Ftr = extract_gesture_features(ds["train_x"])
    Fte = extract_gesture_features(ds["test_x"])
    rf = RandomForestClassifier(n_estimators=120, random_state=seeds[0]).fit(Ftr, ds["train_y"])
    rf_train_s = round(time.monotonic() - t0, 3)
    rf_probs = rf.predict_proba(Fte)
    rf_pred = np.argmax(rf_probs, axis=1)
    rf_pred[np.max(rf_probs, axis=1) < 0.60] = 0
    rf_test = evaluate_gesture_predictions(ds["test_y"], rf_pred, classes)

    # 3. Compact 1D-CNN baseline
    torch.manual_seed(seeds[0])
    cnn = CompactGestureCNN(in_dim=3, ch=96, n_classes=len(classes)).to(device)
    cnn_params = sum(p.numel() for p in cnn.parameters())
    opt_c = torch.optim.AdamW(cnn.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.monotonic()
    for _ in range(epochs):
        cnn.train()
        perm = torch.randperm(len(tr_x))
        for j in range(0, len(tr_x), 64):
            idx = perm[j : j + 64].numpy()
            bx = torch.as_tensor(tr_x[idx], device=device)
            by = torch.as_tensor(ds["train_y"][idx], dtype=torch.long, device=device)
            loss = F.cross_entropy(cnn(bx), by)
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            opt_c.step()
    cnn_train_s = round(time.monotonic() - t0, 3)
    cnn_m = _calibrate_gesture_margin(ds["val_y"], _eval_torch_gesture(cnn, va_x, device, is_cnn=True), classes)
    cnn_test = evaluate_gesture_predictions(
        ds["test_y"], _gesture_logits_to_preds(_eval_torch_gesture(cnn, te_x, device, is_cnn=True), cnn_m), classes
    )

    # 4. LoomNano 100K Time-Series Transformer across 3 matched seeds
    cfg = LoomConfig(
        task_type=3, d_model=64, n_heads=4, d_ff=80, n_layers=3,
        max_ctx=32, vocab_size=0, in_dim=3, out_dims=(len(classes),),
        causal=False, rope_theta=100.0, dropout=0.05,
    )
    seed_runs = []
    best_seed_idx = 0
    best_val_f1 = -1.0
    best_state = None
    best_margin = 0.0

    for si, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = LoomEmbeddedNet(cfg).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.02)
        total_steps = epochs * math.ceil(len(tr_x) / 64)
        step = 0
        t0 = time.monotonic()
        best_vf1 = -1.0
        best_sd = None
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(tr_x))
            for j in range(0, len(tr_x), 64):
                step += 1
                lr = 3e-3 * min(1.0, step / 60.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
                opt.param_groups[0]["lr"] = lr
                idx = perm[j : j + 64].numpy()
                bx = torch.as_tensor(tr_x[idx], device=device)
                by = torch.as_tensor(ds["train_y"][idx], dtype=torch.long, device=device)
                loss = F.cross_entropy(net(bx)[0], by)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                vl = _eval_torch_gesture(net, va_x, device)
                vev = evaluate_gesture_predictions(ds["val_y"], np.argmax(vl, axis=1), classes)
                if vev["macro_f1"] > best_vf1:
                    best_vf1 = vev["macro_f1"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        train_s = round(time.monotonic() - t0, 3)
        net.load_state_dict(best_sd)
        vl = _eval_torch_gesture(net, va_x, device)
        margin = _calibrate_gesture_margin(ds["val_y"], vl, classes)
        val_ev = evaluate_gesture_predictions(ds["val_y"], _gesture_logits_to_preds(vl, margin), classes)
        test_ev = evaluate_gesture_predictions(
            ds["test_y"], _gesture_logits_to_preds(_eval_torch_gesture(net, te_x, device), margin), classes
        )
        seed_runs.append({
            "seed": seed, "steps": total_steps, "train_s": train_s,
            "param_count": net.param_count(), "margin": round(margin, 3),
            "val": val_ev, "test_fp32": test_ev,
        })
        print(f"  [GEST seed={seed}] {train_s}s | val_f1={val_ev['macro_f1']:.4f} | test_f1={test_ev['macro_f1']:.4f} | unk_rej={test_ev['unknown_rejection_rate']:.4f}", flush=True)
        if val_ev["macro_f1"] > best_val_f1:
            best_val_f1 = val_ev["macro_f1"]
            best_seed_idx = si
            best_state = _state_to_numpy(net)
            best_margin = margin

    model_dir = ex_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.from_numpy(v) for k, v in best_state.items()}, model_dir / "gesture_fp32.safetensors")

    cfg_dict = {
        "task_type": 3, "d_model": 64, "n_heads": 4, "d_ff": 80, "n_layers": 3,
        "max_ctx": 32, "vocab_size": 0, "in_dim": 3, "out_dims": [len(classes)],
        "causal": False, "rope_theta": 100.0,
    }
    test_q12 = np.rint(ds["test_x"] * 4096.0).astype(np.int32)
    test_lines = [",".join(str(int(v)) for v in row.reshape(-1)) for row in test_q12]

    quant_reports: dict[str, Any] = {}
    for qname, qmode in (("int4", QUANT_INT4_PER_ROW), ("int8", QUANT_INT8_PER_ROW)):
        blob = pack_lnem_model(best_state, cfg_dict, quant_mode=qmode, threshold_float=best_margin, norm_mean=mean, norm_std=std)
        blob_path = model_dir / f"gesture_{qname}.lnem"
        blob_path.write_bytes(blob)
        export_c_array(blob, f"w_gesture_{qname}", ex_dir / "firmware" / f"weights_gesture_{qname}.h", ex_dir / "firmware" / f"weights_gesture_{qname}.c")

        c_test = run_host_c_batch(c_bin, "batch_series", blob_path, 1, test_lines)
        parsed = ParsedLNEM(blob)
        margin_q12 = parsed.hdr["threshold_q12"]
        parity_diffs = 0
        for idx in range(min(20, len(test_q12))):
            py_logits = parsed.infer_series_classify(test_q12[idx])[0].tolist()
            if py_logits != c_test[idx]["logits"][0]:
                parity_diffs += 1
        assert parity_diffs == 0, f"Gesture {qname} host C vs Python parity mismatch: {parity_diffs}"

        c_preds = np.array([
            0 if (r["pred"][0] != 0 and r["margin"][0] < margin_q12) else r["pred"][0]
            for r in c_test
        ], dtype=np.int32)
        quant_reports[qname] = {
            "blob_bytes": len(blob),
            "sha256": _sha256_bytes(blob),
            "py_vs_c_parity_diffs": parity_diffs,
            "test_host_c": evaluate_gesture_predictions(ds["test_y"], c_preds, classes),
            "max_sat_clamps": max(r["sat"] for r in c_test),
        }

    # Save 120 frozen replay windows (20 per known class + 20 unknown distractors) for physical RP2350 replay
    replay_items = []
    for cls_val in [0, 1, 2, 3, 4, -1]:
        idxs = np.where(ds["test_y"] == cls_val)[0][:20]
        for idx in idxs:
            replay_items.append({
                "label": int(cls_val),
                "q12": test_q12[idx].reshape(-1).tolist(),
            })
    (data_dir / "gesture_replay_120.json").write_text(json.dumps(replay_items) + "\n", encoding="utf-8")

    # Learn-by-doing user modification experiment: add a 6th custom class (`WAVE`) from scratch!
    t0_mod = time.monotonic()
    ds6 = generate_gesture_dataset(seed=202604, include_wave=True, out_dir=data_dir)
    tr6 = ((ds6["train_x"] - ds6["mean"][None, None, :]) / ds6["std"][None, None, :]).astype(np.float32)
    va6 = ((ds6["val_x"] - ds6["mean"][None, None, :]) / ds6["std"][None, None, :]).astype(np.float32)
    te6 = ((ds6["test_x"] - ds6["mean"][None, None, :]) / ds6["std"][None, None, :]).astype(np.float32)
    cfg6 = LoomConfig(
        task_type=3, d_model=64, n_heads=4, d_ff=80, n_layers=3,
        max_ctx=32, vocab_size=0, in_dim=3, out_dims=(len(ds6["classes"]),),
        causal=False, rope_theta=100.0, dropout=0.05,
    )
    torch.manual_seed(seeds[0])
    net6 = LoomEmbeddedNet(cfg6).to(device)
    opt6 = torch.optim.AdamW(net6.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.02)
    for ep in range(epochs):
        net6.train()
        perm = torch.randperm(len(tr6))
        for j in range(0, len(tr6), 64):
            idx = perm[j : j + 64].numpy()
            loss = F.cross_entropy(
                net6(torch.as_tensor(tr6[idx], device=device))[0],
                torch.as_tensor(ds6["train_y"][idx], dtype=torch.long, device=device),
            )
            opt6.zero_grad(set_to_none=True)
            loss.backward()
            opt6.step()
    m6 = _calibrate_gesture_margin(ds6["val_y"], _eval_torch_gesture(net6, va6, device), ds6["classes"])
    ev6_fp32 = evaluate_gesture_predictions(
        ds6["test_y"], _gesture_logits_to_preds(_eval_torch_gesture(net6, te6, device), m6), ds6["classes"]
    )
    cfg6_dict = dict(cfg_dict, out_dims=[len(ds6["classes"])])
    blob6 = pack_lnem_model(_state_to_numpy(net6), cfg6_dict, quant_mode=QUANT_INT4_PER_ROW, threshold_float=m6, norm_mean=ds6["mean"], norm_std=ds6["std"])
    blob6_path = model_dir / "gesture_6cls_wave_int4.lnem"
    blob6_path.write_bytes(blob6)
    te6_lines = [",".join(str(int(v)) for v in row.reshape(-1)) for row in np.rint(ds6["test_x"] * 4096.0).astype(np.int32)]
    c6 = run_host_c_batch(c_bin, "batch_series", blob6_path, 1, te6_lines)
    m6_q12 = int(round(m6 * 4096.0))
    ev6_int4 = evaluate_gesture_predictions(
        ds6["test_y"],
        np.array([0 if (r["pred"][0] != 0 and r["margin"][0] < m6_q12) else r["pred"][0] for r in c6], dtype=np.int32),
        ds6["classes"],
    )
    mod_total_s = round(time.monotonic() - t0_mod, 3)

    report = {
        "example": "C_gesture_controller",
        "dataset_meta": ds["meta"],
        "selected_seed": seeds[best_seed_idx],
        "selected_margin": round(best_margin, 3),
        "param_count": seed_runs[best_seed_idx]["param_count"],
        "loomnano_seeds": seed_runs,
        "loomnano_quantized": quant_reports,
        "baselines": {
            "threshold_rules": rule_test,
            "random_forest_18feat": {"train_s": rf_train_s, "test": rf_test},
            "compact_1d_cnn": {"param_count": cnn_params, "train_s": cnn_train_s, "test": cnn_test},
        },
        "user_modification_add_wave_class": {
            "classes": ds6["classes"],
            "param_count": net6.param_count(),
            "blob_bytes": len(blob6),
            "blob_sha256": _sha256_bytes(blob6),
            "end_to_end_retrain_export_s": mod_total_s,
            "test_fp32": ev6_fp32,
            "test_int4_host_c": ev6_int4,
        },
    }
    (ex_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedded-root", type=Path, required=True)
    ap.add_argument("--c-bin", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--only", choices=["all", "rgb", "anomaly", "gesture"], default="all")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(4)
    print(f"[loom_kit] Training on device={device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}, threads={torch.get_num_threads()}), seeds={args.seeds}", flush=True)

    summary: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.only in ("all", "rgb"):
        print("\n=== Training & Evaluating Example A: RGB Commands ===", flush=True)
        summary["rgb"] = train_and_eval_rgb(args.embedded_root, args.c_bin, args.seeds, device, epochs=args.epochs)
    if args.only in ("all", "anomaly"):
        print("\n=== Training & Evaluating Example B: Sensor Anomaly ===", flush=True)
        summary["anomaly"] = train_and_eval_anomaly(args.embedded_root, args.c_bin, args.seeds, device, epochs=args.epochs)
    if args.only in ("all", "gesture"):
        print("\n=== Training & Evaluating Example C: Gesture Controller ===", flush=True)
        summary["gesture"] = train_and_eval_gesture(args.embedded_root, args.c_bin, args.seeds, device, epochs=args.epochs)

    out_path = args.embedded_root / "benchmarks" / "host_training_eval_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Merge per-example eval_report.json files so --only runs never drop other examples
    for key, rel in [
        ("rgb", "examples/rgb_commands/eval_report.json"),
        ("anomaly", "examples/sensor_anomaly/eval_report.json"),
        ("gesture", "examples/gesture_controller/eval_report.json"),
    ]:
        if key not in summary and (args.embedded_root / rel).is_file():
            summary[key] = json.loads((args.embedded_root / rel).read_text(encoding="utf-8"))
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[loom_kit] Wrote summary -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
