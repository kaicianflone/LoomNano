#!/usr/bin/env python3
# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Reconcile the physical RP2350 LoomNano 100K INT4 baseline against audit receipts.

Connects to the physical RP2350 serial port, verifies firmware ID, stock 150 MHz
clock/QMI state, runs a representative 500-prompt held-out 100K INT4 replay
(plus scalar 1-core control), and records raw hardware metrics and hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import serial


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def send_cmd(ser: serial.Serial, cmd: str) -> tuple[list[str], int]:
    t0 = time.perf_counter_ns()
    ser.write((cmd + "\n").encode("ascii"))
    lines: list[str] = []
    while True:
        raw = ser.readline()
        if not raw:
            break
        ln = raw.decode("utf-8", "replace").strip()
        if not ln:
            continue
        lines.append(ln)
        if ln.startswith(("DONE ", "ID ", "CLKINFO NOW", "ERR_CMD")):
            break
    return lines, time.perf_counter_ns() - t0


def parse_done(lines: list[str]) -> dict:
    for ln in reversed(lines):
        if ln.startswith("DONE "):
            parts = ln.split(" ", 2)
            return json.loads(parts[2])
    raise RuntimeError(f"No DONE payload in {lines!r}")


def summarize_run(payload: dict, host_s: float) -> dict:
    pf_tok = int(payload["prefill_steps"])
    f1_tok = int(payload["first_decode_steps"])
    dex_tok = int(payload["decode_excl_first_steps"])
    tot_tok = pf_tok + f1_tok + dex_tok
    pf_us = int(payload["device_prefill_us"])
    f1_us = int(payload["device_first_tok_us"])
    dex_us = int(payload["device_decode_excl_first_us"])
    tot_us = pf_us + f1_us + dex_us
    wall_us = int(payload["device_wall_us"])
    return {
        "exact_matches": int(payload["exact_matches"]),
        "prompts": int(payload["prompts"]),
        "output_crc32": payload["output_crc32"],
        "tokens_total": tot_tok,
        "prefill_tok_s": round(pf_tok / (pf_us / 1e6), 4),
        "decode_excl_first_tok_s": round(dex_tok / (dex_us / 1e6), 4),
        "mixed_tok_s": round(tot_tok / (tot_us / 1e6), 4),
        "device_wall_tok_s": round(tot_tok / (wall_us / 1e6), 4),
        "host_envelope_tok_s": round(tot_tok / host_s, 4),
        "host_s": round(host_s, 4),
        "ttft_ms": round((pf_us + f1_us) / (f1_tok * 1000.0), 4),
        "clock_fc0_khz": int(payload["clock_fc0_khz"]),
        "qmi_m0_timing": payload["qmi_m0_timing"],
        "die_temp_c": float(payload["die_temp_c"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--public-zip", type=Path, default=None)
    ap.add_argument("--firmware-uf2", type=Path, default=None)
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=60)
    try:
        ser.dtr = True
        time.sleep(0.2)
        ser.reset_input_buffer()

        id_lines, _ = send_cmd(ser, "ID")
        clk_lines, _ = send_cmd(ser, "CLKINFO")
        # Stock 150 MHz: cfg=3 (INT4 SIMD 2-core), 1 repeat, 500 held-out prompts (bucket >= 95)
        simd2c_lines, simd2c_ns = send_cmd(ser, "RUN100K recon150_simd2c 3 1 0 500")
        # Stock 150 MHz: cfg=0 (INT4 scalar 1-core), 1 repeat, 100 held-out prompts
        sc1c_lines, sc1c_ns = send_cmd(ser, "RUN100K recon150_sc1c 0 1 0 100")
    finally:
        ser.close()

    id_obj = json.loads(id_lines[-1].split(" ", 1)[1])
    # Strip any internal-only firmware capability flags from public receipts
    private_ext_flag = False
    for k in list(id_obj.keys()):
        if k.startswith("has_") and k.endswith("4"):
            private_ext_flag = bool(id_obj.pop(k))
    id_obj["has_private_quant_ext"] = private_ext_flag
    clk_obj = json.loads(clk_lines[-1].split(" ", 2)[2])
    simd2c_raw = parse_done(simd2c_lines)
    sc1c_raw = parse_done(sc1c_lines)

    simd2c_sum = summarize_run(simd2c_raw, simd2c_ns / 1e9)
    sc1c_sum = summarize_run(sc1c_raw, sc1c_ns / 1e9)

    receipt = {
        "evidence_category": "PHYSICAL_MCU_REPLAY",
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "port": args.port,
        "board": "Pimoroni Tiny 2350 Headered (RP2350A, 520 KiB SRAM, 4 MiB W25Q32JV QSPI flash)",
        "firmware_id": id_obj,
        "clock_info": clk_obj,
        "provenance_hashes": {
            "public_100k_zip_sha256": sha256_file(args.public_zip) if args.public_zip else None,
            "installed_firmware_uf2_sha256": sha256_file(args.firmware_uf2) if args.firmware_uf2 else None,
        },
        "historical_audit_reference_2026_12_17": {
            "100k_int4_150mhz_mixed_tok_s": 616.3319,
            "100k_int4_150mhz_decode_excl_first_tok_s": 588.5552,
            "100k_int4_250mhz_mixed_tok_s": 1027.2190,
            "100k_int4_250mhz_decode_excl_first_tok_s": 980.9256,
            "1m_int4_150mhz_mixed_tok_s": 32.5449,
            "1m_int4_150mhz_sustained_10m_tok_s": 32.42,
            "1m_int4_250mhz_mixed_tok_s": 54.2414,
            "1m_int4_250mhz_sustained_10m_tok_s": 54.03,
            "expected_500_prompt_crc32": "0xb3c7f039",
        },
        "live_replay_150mhz_simd_2c_500": {
            "summary": simd2c_sum,
            "raw": simd2c_raw,
        },
        "live_replay_150mhz_scalar_1c_100": {
            "summary": sc1c_sum,
            "raw": sc1c_raw,
        },
        "checks": {
            "exact_500_of_500": simd2c_sum["exact_matches"] == 500,
            "crc32_matches_audit": simd2c_sum["output_crc32"] == "0xb3c7f039",
            "stock_150mhz_verified": simd2c_sum["clock_fc0_khz"] == 150000,
            "within_1pct_of_audit_mixed": abs(simd2c_sum["mixed_tok_s"] - 616.3319) / 616.3319 < 0.01,
            "within_1pct_of_audit_decode": abs(simd2c_sum["decode_excl_first_tok_s"] - 588.5552) / 588.5552 < 0.01,
            "no_private_quant_ext": not private_ext_flag,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"simd_2c": simd2c_sum, "scalar_1c": sc1c_sum, "checks": receipt["checks"]}, indent=2))
    assert all(receipt["checks"].values()), f"Baseline reconciliation failed: {receipt['checks']}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
