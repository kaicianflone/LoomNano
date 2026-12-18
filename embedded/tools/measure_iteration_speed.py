#!/usr/bin/env python3
# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Measure timestamped end-to-end warm developer iteration speed across 3 cycles:
  1. Data generation & split preparation
  2. From-scratch training (25 epochs on Host CPU, Example B 96K model)
  3. Validation + threshold calibration
  4. INT4 quantization, LNEM packing & C header export
  5. RP2350 Pico SDK Ninja incremental firmware rebuild
  6. Software BOOTSEL + UF2 transfer/flash to physical Tiny 2350
  7. First verified inference decision over USB serial
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from hardware_bench import flash_uf2, parse_json_tail, send_cmd, wait_for_com


def run_single_warm_iteration(
    iter_idx: int,
    port: str,
    embedded_root: Path,
    wsl_embedded_root: str,
    epochs: int = 25,
) -> dict:
    stages: dict[str, float] = {}
    t_all = time.perf_counter()

    # Stages 1-4 inside WSL venv
    res = subprocess.run(
        [
            "wsl", "-d", "Ubuntu-24.04", "-e", "bash", "-c",
            f'PYTHONPATH="{wsl_embedded_root}/tools" "$HOME/loomnano-embedded-venv/bin/python" '
            f'-m loom_kit.iter_stage --seed {202620 + iter_idx} --epochs {epochs} --out-dir "$HOME/tmp_loom/iter_{iter_idx}"'
        ],
        capture_output=True, text=True, check=True,
    )
    host_stages = json.loads(res.stdout.strip().splitlines()[-1])
    stages["data_gen_s"] = host_stages["data_gen_s"]
    stages["train_s"] = host_stages["train_s"]
    stages["validate_s"] = host_stages["validate_s"]
    stages["quant_export_s"] = host_stages["quant_export_s"]

    # Stage 5: Incremental Ninja rebuild (touch weights_anomaly_int4.c to force real compile+link+uf2)
    t5 = time.perf_counter()
    subprocess.run(
        [
            "wsl", "-d", "Ubuntu-24.04", "-e", "bash", "-c",
            f'export PATH="$HOME/tools/cmake/bin:$HOME/tools/bin:$HOME/tools/arm-gcc/bin:$PATH"; '
            f'export PICO_SDK_PATH="$HOME/tools/pico-sdk"; '
            f'touch "{wsl_embedded_root}/examples/sensor_anomaly/firmware/weights_anomaly_int4.c"; '
            f'cmake --build "$HOME/build_loomnano_starter_kit" --target loomnano_sensor_anomaly -j"$(nproc)" >/dev/null && '
            f'cp "$HOME/build_loomnano_starter_kit/loomnano_sensor_anomaly.uf2" "{wsl_embedded_root}/release/loomnano_sensor_anomaly.uf2"'
        ],
        check=True,
    )
    stages["firmware_build_s"] = round(time.perf_counter() - t5, 3)

    # Stage 6: Software BOOTSEL + UF2 transfer/flash to physical Tiny 2350
    uf2 = embedded_root / "release" / "loomnano_sensor_anomaly.uf2"
    stages["flash_s"] = flash_uf2(port, uf2)

    # Stage 7: First verified decision over USB serial
    t7 = time.perf_counter()
    ser = wait_for_com(port)
    try:
        ln, _ = send_cmd(ser, "ANOM_BENCH int4 2 1", "BENCH ")
        dec = parse_json_tail(ln)
    finally:
        ser.close()
    stages["first_decision_s"] = round(time.perf_counter() - t7, 3)
    stages["total_s"] = round(time.perf_counter() - t_all, 3)
    stages["first_decision_us"] = dec.get("mean_us")
    stages["first_decision_errors"] = dec.get("errors")
    return stages


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--embedded-root", type=Path, required=True)
    ap.add_argument("--wsl-embedded-root", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    iters = []
    for i in range(args.runs):
        print(f"=== Warm Iteration {i + 1}/{args.runs} ===", flush=True)
        r = run_single_warm_iteration(i, args.port, args.embedded_root, args.wsl_embedded_root, epochs=args.epochs)
        print(json.dumps(r, indent=2), flush=True)
        iters.append(r)

    keys = ["data_gen_s", "train_s", "validate_s", "quant_export_s", "firmware_build_s", "flash_s", "first_decision_s", "total_s"]
    agg = {}
    for k in keys:
        vals = [it[k] for it in iters]
        agg[k] = {
            "median_s": round(statistics.median(vals), 3),
            "min_s": round(min(vals), 3),
            "max_s": round(max(vals), 3),
        }

    # Restore All-in-One Starter Demo onto board at stock 150 MHz after iteration benchmark
    demo_uf2 = args.embedded_root / "release" / "loomnano_starter_demo.uf2"
    if demo_uf2.is_file():
        flash_uf2(args.port, demo_uf2)

    report = {
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "port": args.port,
        "reference_task": "Example B (Sensor Anomaly, 96,131 params, full 25-epoch training)",
        "epochs_per_warm_iter": args.epochs,
        "train_device": "Host CPU (WSL PyTorch 2.6.0+cpu, 4 threads)",
        "runs": iters,
        "summary": agg,
        "primary_bottleneck": max(keys[:-1], key=lambda k: agg[k]["median_s"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved iteration report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
