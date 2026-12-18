# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Unified CLI for the LoomNano Embedded Starter Kit.

Examples:
  python -m loom_kit generate --example all
  python -m loom_kit train --example all --seeds 101 202 303
  python -m loom_kit verify --model embedded/examples/rgb_commands/models/rgb_int4.lnem
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .anomaly_task import generate_anomaly_dataset
from .gesture_task import generate_gesture_dataset
from .quant_export import ParsedLNEM
from .rgb_task import generate_rgb_dataset
from .train_all import main as train_all_main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="loom_kit", description="LoomNano Embedded Starter Kit CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate deterministic frozen datasets")
    p_gen.add_argument("--example", choices=["all", "rgb", "anomaly", "gesture"], default="all")
    p_gen.add_argument("--embedded-root", type=Path, default=Path("embedded"))

    p_tr = sub.add_parser("train", help="Train, evaluate, quantize, export, and verify models")
    p_tr.add_argument("--example", choices=["all", "rgb", "anomaly", "gesture"], default="all")
    p_tr.add_argument("--embedded-root", type=Path, default=Path("embedded"))
    p_tr.add_argument("--c-bin", type=Path, required=True)
    p_tr.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    p_tr.add_argument("--epochs", type=int, default=35)
    p_tr.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    p_ver = sub.add_parser("verify", help="Verify LNEM model header and CRC-32 integrity")
    p_ver.add_argument("--model", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "generate":
        if args.example in ("all", "rgb"):
            b = generate_rgb_dataset(out_dir=args.embedded_root / "examples" / "rgb_commands" / "data")
            print("RGB dataset SHA-256:", b["sha256"])
        if args.example in ("all", "anomaly"):
            d = generate_anomaly_dataset(out_dir=args.embedded_root / "examples" / "sensor_anomaly" / "data")
            print("Anomaly dataset SHA-256:", d["meta"]["npz_sha256"])
        if args.example in ("all", "gesture"):
            g = generate_gesture_dataset(out_dir=args.embedded_root / "examples" / "gesture_controller" / "data")
            print("Gesture dataset SHA-256:", g["meta"]["npz_sha256"])
        return 0

    if args.cmd == "train":
        sys.argv = [
            "train_all",
            "--embedded-root", str(args.embedded_root),
            "--c-bin", str(args.c_bin),
            "--only", args.example,
            "--epochs", str(args.epochs),
            "--device", args.device,
            "--seeds", *[str(s) for s in args.seeds],
        ]
        return train_all_main()

    if args.cmd == "verify":
        blob = args.model.read_bytes()
        parsed = ParsedLNEM(blob)
        print(json.dumps(parsed.hdr, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
