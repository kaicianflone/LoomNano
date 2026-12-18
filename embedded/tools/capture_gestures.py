# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Desktop gesture capture & labeling helper for Example C (live I2C or CSV import)."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


def capture_from_serial(port: str, baud: int, label: str, n_windows: int, out_csv: Path) -> None:
    import serial

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not out_csv.exists()
    ser = serial.Serial(port, baud, timeout=5)
    try:
        ser.dtr = True
        time.sleep(0.2)
        with out_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(["timestamp_utc", "label", "sample_idx", "ax", "ay", "az"])
            for win_i in range(n_windows):
                print(f"[{win_i + 1}/{n_windows}] Perform '{label}' now...", flush=True)
                ser.write(b"CAPTURE_IMU 32\n")
                for s_i in range(32):
                    line = ser.readline().decode("utf-8", "replace").strip()
                    if not line.startswith("IMU "):
                        raise RuntimeError(f"Expected IMU sample, got: {line!r}")
                    parts = line.split()
                    w.writerow([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), label, s_i, parts[1], parts[2], parts[3]])
                print("  captured.", flush=True)
    finally:
        ser.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture labeled 3-axis IMU gesture windows over USB serial.")
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--label", required=True, help="Class label, e.g. SHAKE, DOUBLE_TAP, WAVE")
    ap.add_argument("--windows", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("captured_gestures.csv"))
    args = ap.parse_args()
    capture_from_serial(args.port, args.baud, args.label, args.windows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
