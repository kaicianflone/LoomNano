#!/usr/bin/env python3
# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Offline interactive USB serial CLI for the LoomNano Embedded Starter Kit."""
from __future__ import annotations

import argparse
import sys
import time

import serial


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive offline serial CLI for LoomNano RP2350 Starter Kit.")
    ap.add_argument("--port", default="COM8", help="Serial port (e.g. COM8 or /dev/ttyACM0)")
    ap.add_argument("--baud", type=int, default=115200)
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=2)
    ser.dtr = True
    time.sleep(0.2)
    ser.reset_input_buffer()

    print(f"Connected to {args.port} @ {args.baud}. Type English RGB commands (e.g. 'turn the light teal')")
    print("or raw firmware commands (ID, CLKINFO, I2C_SCAN, HELP, BOOTSEL). Type 'quit' to exit.\n")

    try:
        while True:
            try:
                line = input("loom> ").strip()
            except EOFError:
                break
            if not line or line.lower() in ("quit", "exit"):
                break
            upper = line.split()[0].upper()
            raw_cmds = {"ID", "CLKINFO", "HELP", "I2C_SCAN", "SETCLK", "BOOTSEL", "RGB", "RGB_EVAL", "RGB_BENCH", "ANOM_BENCH", "GEST_BENCH"}
            wire = line if upper in raw_cmds else f"RGB {line}"
            ser.write((wire + "\n").encode("ascii", errors="ignore"))
            ser.flush()
            resp = ser.readline().decode("utf-8", "replace").strip()
            print(resp)
    finally:
        ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
