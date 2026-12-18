#!/usr/bin/env python3
# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Merge per-project physical RP2350 silicon benchmark logs and verify silicon vs. Host-C parity."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

EMBEDDED = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDED / "tools"))

from loom_kit.anomaly_task import evaluate_anomaly_sessions
from loom_kit.gesture_task import BASE_CLASSES, evaluate_gesture_predictions
from loom_kit.quant_export import ParsedLNEM
from loom_kit.rgb_task import evaluate_rgb_predictions, tokenize_command
import numpy as np


def main() -> int:
    b = EMBEDDED / "benchmarks"
    merged = json.loads((b / "silicon_benchmarks_raw.json").read_text(encoding="utf-8"))
    for key, fname in [
        ("anomaly", "silicon_anomaly_raw.json"),
        ("gesture", "silicon_gesture_raw.json"),
        ("demo_all", "silicon_demo_raw.json"),
    ]:
        p = b / fname
        if p.is_file():
            merged[key] = json.loads(p.read_text(encoding="utf-8"))[key]

    merged["boards_used"] = {
        "COM8": "Pimoroni Tiny 2350 Headered (RP2350A, 520 KiB SRAM, 4 MiB W25Q32JV) — 100K baseline, Examples A & C",
        "COM9": "Pimoroni Tiny 2350 Headered (RP2350A, 520 KiB SRAM, 4 MiB W25Q32JV) — Example B, All-in-One Demo, warm iterations",
    }

    # Verify physical RP2350 outputs against Python bit-exact fixed-point reference (ParsedLNEM)
    parity: dict[str, dict] = {}

    # 1. Example A: 120 challenge prompts (INT4)
    rgb_model = ParsedLNEM((EMBEDDED / "examples" / "rgb_commands" / "models" / "rgb_int4.lnem").read_bytes())
    rgb_golden = json.loads((EMBEDDED / "examples" / "rgb_commands" / "data" / "rgb_golden_challenge.json").read_text())
    rgb_sil = merged["rgb"]["challenge_replay_int4_120"]
    rgb_mm = 0
    rgb_preds = []
    thr_rgb = rgb_model.hdr["threshold_q12"]
    for item, sr in zip(rgb_golden, rgb_sil):
        logits = rgb_model.infer_tokens_classify(item["tokens"])
        order = np.argsort(logits[0])
        pi = int(order[-1])
        mg = int(logits[0][order[-1]] - logits[0][order[-2]])
        if pi != 5 and mg < thr_rgb:
            pi = 5
        pc, pb, pm = int(np.argmax(logits[1])), int(np.argmax(logits[2])), int(np.argmax(logits[3]))
        if (pi, pc, pb * 10, pm, mg) != (sr["intent"], sr["color"], sr["brightness"], sr["mode"], sr["margin_q12"]):
            rgb_mm += 1
        rgb_preds.append((sr["intent"], sr["color"], sr["brightness"] // 10, sr["mode"]))
    rgb_eval = evaluate_rgb_predictions(rgb_golden, rgb_preds)
    parity["rgb_int4_120_challenge"] = {"mismatches_vs_host_ref": rgb_mm, "total": len(rgb_sil), "silicon_metrics": rgb_eval}

    # 2. Example B: 120 replay windows (INT4)
    an_model = ParsedLNEM((EMBEDDED / "examples" / "sensor_anomaly" / "models" / "anomaly_int4.lnem").read_bytes())
    an_src = json.loads((EMBEDDED / "examples" / "sensor_anomaly" / "data" / "anomaly_replay_120.json").read_text())
    an_sil = merged["anomaly"]["replay_int4_120"]
    an_mm = 0
    tp = fp = tn = fn = 0
    for item, sr in zip(an_src, an_sil):
        arr = np.asarray(item["q12"], dtype=np.int32).reshape(32, 3)
        py_mse, py_max = an_model.infer_series_anomaly(arr)
        if py_mse != sr["mse_q12"] or py_max != sr["max_step_q12"]:
            an_mm += 1
        y = int(item["label"])
        p_flag = 1 if sr["is_anomaly"] else 0
        if y == 1 and p_flag == 1: tp += 1
        elif y == 0 and p_flag == 1: fp += 1
        elif y == 0 and p_flag == 0: tn += 1
        else: fn += 1
    parity["anomaly_int4_120_replay"] = {
        "mismatches_vs_host_ref": an_mm, "total": len(an_sil),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "fault_injection": merged["anomaly"]["fault_injection_response"],
    }

    # 3. Example C: 120 replay windows (INT4)
    ge_model = ParsedLNEM((EMBEDDED / "examples" / "gesture_controller" / "models" / "gesture_int4.lnem").read_bytes())
    ge_src = json.loads((EMBEDDED / "examples" / "gesture_controller" / "data" / "gesture_replay_120.json").read_text())
    ge_sil = merged["gesture"]["replay_int4_120"]
    ge_mm = 0
    ge_true = []
    ge_pred = []
    thr_ge = ge_model.hdr["threshold_q12"]
    for item, sr in zip(ge_src, ge_sil):
        arr = np.asarray(item["q12"], dtype=np.int32).reshape(32, 3)
        logits = ge_model.infer_series_classify(arr)[0]
        order = np.argsort(logits)
        pi = int(order[-1])
        mg = int(logits[order[-1]] - logits[order[-2]])
        if pi != 0 and mg < thr_ge:
            pi = 0
        if pi != sr["pred"] or mg != sr["margin_q12"]:
            ge_mm += 1
        ge_true.append(int(item["label"]))
        ge_pred.append(int(sr["pred"]))
    ge_eval = evaluate_gesture_predictions(np.asarray(ge_true), np.asarray(ge_pred), BASE_CLASSES)
    parity["gesture_int4_120_replay"] = {"mismatches_vs_host_ref": ge_mm, "total": len(ge_sil), "silicon_metrics": ge_eval}

    merged["silicon_vs_host_ref_parity"] = parity
    (b / "silicon_benchmarks_raw.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    # Print crisp summary
    for k in ("rgb", "anomaly", "gesture"):
        s = merged[k]
        print(f"\n=== {k.upper()} ({s['evidence_category']}) ===")
        for bk, bv in s["benches_150mhz"].items():
            d = bv["device"]
            print(f"  150MHz {bk:18s}: p50={d['p50_us']/1000:6.2f}ms p95={d['p95_us']/1000:6.2f}ms p99={d['p99_us']/1000:6.2f}ms dec/s={d['decisions_per_s']:7.2f} crc={d['crc32']} err={d['errors']}")
        for bk in ("int4_simd_2c", "int8_simd_2c"):
            d = s["benches_250mhz_oc"][bk]["device"]
            print(f"  250MHz {bk:18s}: p50={d['p50_us']/1000:6.2f}ms p95={d['p95_us']/1000:6.2f}ms dec/s={d['decisions_per_s']:7.2f} fc0={d['fc0_khz']}")
        st = s["sustained_150mhz"]["device"]
        print(f"  10min sustained: {st['duration_s']}s reqs={st['requests']} crc_mm={st['crc_mismatches']} err={st['errors']} stack={st['stack_peak_b']}B temp={st['temp_start_c']}->{st['temp_end_c']}C")
    print("\n=== SILICON VS HOST-REF BIT-EXACT PARITY ===")
    print(json.dumps(parity, indent=2))
    assert rgb_mm == 0 and an_mm == 0 and ge_mm == 0, f"Silicon parity mismatches: {rgb_mm}, {an_mm}, {ge_mm}"
    print("\nALL 360/360 SILICON REPLAYS MATCHED HOST FIXED-POINT REFERENCE BIT-FOR-BIT (0 MISMATCHES)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
