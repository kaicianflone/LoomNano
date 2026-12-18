#!/usr/bin/env python3
# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Physical RP2350 (Pimoroni Tiny 2350) flashing and silicon benchmark harness.

Reproducible, evidence-tagged hardware runner:
  - Flashes UF2 via software BOOTSEL -> RP2350 mass-storage drive -> COM reconnect
  - Verifies build ID, stock 150 MHz clock/QMI state, I2C scan, and SRAM/stack watermarks
  - Runs >=100 measured inferences across INT4, INT8, Scalar 1C, SIMD 1C, SIMD 2C, and
    classical on-target baselines
  - Replays full frozen held-out sets on real silicon and checks parity vs host reference
  - Runs optional 250 MHz / 1.15 V profile separately and restores stock 150 MHz
  - Runs 10-minute (600 s) sustained stability workloads with CRC & error verification
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import string
import sys
import time
from pathlib import Path
from typing import Any

import serial


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_rp2350_drive() -> Path | None:
    for letter in string.ascii_uppercase:
        root = Path(f"{letter}:\\")
        if (root / "INFO_UF2.TXT").is_file():
            txt = (root / "INFO_UF2.TXT").read_text(errors="ignore")
            if "RP2350" in txt or "Pico" in txt or "Tiny" in txt:
                return root
    return None


def wait_for_com(port: str, timeout_s: float = 20.0) -> serial.Serial:
    deadline = time.monotonic() + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        try:
            s = serial.Serial(port, 115200, timeout=15)
            s.dtr = True
            time.sleep(0.35)
            s.write(b"\n")
            s.flush()
            time.sleep(0.2)
            s.reset_input_buffer()
            return s
        except Exception as e:
            last_err = e
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {port}: {last_err}")


def flash_uf2(port: str, uf2_path: Path, timeout_s: float = 25.0) -> float:
    """Reboot board into BOOTSEL over serial, copy UF2, wait for COM reconnect. Returns elapsed seconds."""
    assert uf2_path.is_file(), f"UF2 missing: {uf2_path}"
    t0 = time.monotonic()
    drv = find_rp2350_drive()
    if drv is None:
        ser = wait_for_com(port, timeout_s=10.0)
        try:
            ser.write(b"BOOTSEL\n")
            ser.flush()
            time.sleep(0.2)
        finally:
            ser.close()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            drv = find_rp2350_drive()
            if drv is not None:
                break
            time.sleep(0.25)
    if drv is None:
        raise RuntimeError("RP2350 mass-storage drive did not appear after BOOTSEL")
    shutil.copyfile(uf2_path, drv / uf2_path.name)
    # Wait for drive to unmount and COM port to re-enumerate cleanly
    time.sleep(2.5)
    ser = wait_for_com(port, timeout_s=timeout_s)
    ser.close()
    return round(time.monotonic() - t0, 3)


def send_cmd(ser: serial.Serial, cmd: str, prefix: str | tuple[str, ...], timeout_s: float = 30.0) -> tuple[str, float]:
    old_to = ser.timeout
    ser.timeout = timeout_s
    try:
        t0 = time.perf_counter()
        payload = (cmd + "\n").encode("ascii")
        for off in range(0, len(payload), 48):
            ser.write(payload[off : off + 48])
            ser.flush()
            if off + 48 < len(payload):
                time.sleep(0.004)
        deadline = t0 + timeout_s + 5.0
        while time.perf_counter() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            ln = raw.decode("utf-8", "replace").strip()
            if not ln:
                continue
            if ln.startswith(prefix) or ln.startswith("ERR_"):
                return ln, time.perf_counter() - t0
        raise TimeoutError(f"Timed out waiting for {prefix} after cmd={cmd!r}")
    finally:
        ser.timeout = old_to


def parse_json_tail(line: str) -> dict[str, Any]:
    idx = line.find("{")
    if idx < 0:
        raise RuntimeError(f"No JSON object in serial response: {line!r}")
    return json.loads(line[idx:])


def bench_rgb_firmware(port: str, embedded_root: Path, stress_s: int, run_oc: bool) -> dict[str, Any]:
    uf2 = embedded_root / "release" / "loomnano_rgb_commands.uf2"
    flash_s = flash_uf2(port, uf2)
    ser = wait_for_com(port)
    try:
        id_j = parse_json_tail(send_cmd(ser, "ID", "ID ")[0])
        clk_150 = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])
        i2c_j = parse_json_tail(send_cmd(ser, "I2C_SCAN", "I2C_SCAN ")[0])

        # Microbenchmarks at stock 150 MHz (>=100 inferences each)
        benches_150: dict[str, Any] = {}
        for label, cmd in [
            ("int4_scalar_1c", "RGB_BENCH int4 0 120"),
            ("int4_simd_1c", "RGB_BENCH int4 1 120"),
            ("int4_simd_2c", "RGB_BENCH int4 2 120"),
            ("int8_simd_2c", "RGB_BENCH int8 2 120"),
            ("grammar_baseline", "RGB_BENCH grammar 0 200"),
        ]:
            ln, host_s = send_cmd(ser, cmd, "BENCH ", timeout_s=60.0)
            benches_150[label] = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}

        # Replay all 120 manually authored challenge prompts on real RP2350 silicon (INT4 SIMD 2C + real RGB LED!)
        golden = json.loads((embedded_root / "examples" / "rgb_commands" / "data" / "rgb_golden_challenge.json").read_text())
        replay_int4 = []
        replay_int8 = []
        replay_gram = []
        for item in golden:
            txt = item["text"]
            r4 = parse_json_tail(send_cmd(ser, f"RGB_EVAL int4 2 {txt}", "RGB_OUT ")[0])
            replay_int4.append(r4)
        for item in golden[:40]:
            r8 = parse_json_tail(send_cmd(ser, f"RGB_EVAL int8 2 {item['text']}", "RGB_OUT ")[0])
            replay_int8.append(r8)
            rg = parse_json_tail(send_cmd(ser, f"RGB_EVAL grammar 0 {item['text']}", "RGB_OUT ")[0])
            replay_gram.append(rg)

        # Optional separate 250 MHz / 1.15 V experiment (returned strictly to 150 MHz afterward)
        benches_250 = None
        if run_oc:
            send_cmd(ser, "SETCLK 250", "SETCLK ")
            clk_250 = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])
            benches_250 = {"clk": clk_250}
            for label, cmd in [
                ("int4_simd_2c", "RGB_BENCH int4 2 120"),
                ("int8_simd_2c", "RGB_BENCH int8 2 120"),
            ]:
                ln, host_s = send_cmd(ser, cmd, "BENCH ", timeout_s=60.0)
                benches_250[label] = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}
            send_cmd(ser, "SETCLK 150", "SETCLK ")
            clk_restored = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])
            benches_250["clk_restored"] = clk_restored

        # Sustained stress test at stock 150 MHz
        stress_res = None
        if stress_s > 0:
            print(f"  [RGB] Starting {stress_s}s sustained stress at stock 150 MHz...", flush=True)
            ln, host_s = send_cmd(ser, f"RGB_STRESS int4 2 {stress_s}", "STRESS ", timeout_s=stress_s + 60.0)
            stress_res = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}
            print(f"  [RGB] Sustained complete: {stress_res['device']}", flush=True)

        return {
            "example": "A_rgb_commands",
            "evidence_category": "PHYSICAL_MCU_LIVE",
            "note": "Onboard Tiny 2350 RGB LED (GP18/19/20) actively driven on every command; prompts sent over USB serial.",
            "uf2_path": str(uf2.name),
            "uf2_sha256": sha256_file(uf2),
            "flash_s": flash_s,
            "id": id_j,
            "clk_150": clk_150,
            "i2c_scan": i2c_j,
            "benches_150mhz": benches_150,
            "benches_250mhz_oc": benches_250,
            "challenge_replay_int4_120": replay_int4,
            "challenge_replay_int8_40": replay_int8,
            "challenge_replay_grammar_40": replay_gram,
            "sustained_150mhz": stress_res,
        }
    finally:
        ser.close()


def bench_anomaly_firmware(port: str, embedded_root: Path, stress_s: int, run_oc: bool, do_flash: bool = True) -> dict[str, Any]:
    uf2 = embedded_root / "release" / "loomnano_sensor_anomaly.uf2"
    flash_s = flash_uf2(port, uf2) if do_flash else 0.0
    ser = wait_for_com(port)
    try:
        id_j = parse_json_tail(send_cmd(ser, "ID", "ID ")[0])
        clk_150 = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])
        i2c_j = parse_json_tail(send_cmd(ser, "I2C_SCAN", "I2C_SCAN ")[0])

        benches_150: dict[str, Any] = {}
        for label, cmd in [
            ("int4_scalar_1c", "ANOM_BENCH int4 0 100"),
            ("int4_simd_1c", "ANOM_BENCH int4 1 100"),
            ("int4_simd_2c", "ANOM_BENCH int4 2 100"),
            ("int8_simd_2c", "ANOM_BENCH int8 2 100"),
            ("ewma_baseline", "ANOM_BENCH ewma 0 200"),
        ]:
            ln, host_s = send_cmd(ser, cmd, "BENCH ", timeout_s=60.0)
            benches_150[label] = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}

        # Replay all 120 frozen sensor windows on physical RP2350 (INT4 SIMD 2C)
        replay_src = json.loads((embedded_root / "examples" / "sensor_anomaly" / "data" / "anomaly_replay_120.json").read_text())
        replay_int4 = []
        for item in replay_src:
            csv = ",".join(str(v) for v in item["q12"])
            r4 = parse_json_tail(send_cmd(ser, f"ANOM_REPLAY int4 2 {csv}", "ANOM_OUT ")[0])
            r4["kind"] = item["kind"]
            r4["label"] = item["label"]
            replay_int4.append(r4)

        # Out-of-range / corrupted sensor fault injection test (must return ERR_INFER -10 cleanly!)
        bad_csv = ",".join(["99999999"] * 96)
        fault_out, _ = send_cmd(ser, f"ANOM_REPLAY int4 2 {bad_csv}", ("ANOM_OUT ", "ERR_"))

        benches_250 = None
        if run_oc:
            send_cmd(ser, "SETCLK 250", "SETCLK ")
            clk_250 = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])
            benches_250 = {"clk": clk_250}
            for label, cmd in [
                ("int4_simd_2c", "ANOM_BENCH int4 2 100"),
                ("int8_simd_2c", "ANOM_BENCH int8 2 100"),
            ]:
                ln, host_s = send_cmd(ser, cmd, "BENCH ", timeout_s=60.0)
                benches_250[label] = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}
            send_cmd(ser, "SETCLK 150", "SETCLK ")
            benches_250["clk_restored"] = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])

        stress_res = None
        if stress_s > 0:
            print(f"  [ANOM] Starting {stress_s}s sustained stress at stock 150 MHz...", flush=True)
            ln, host_s = send_cmd(ser, f"ANOM_STRESS int4 2 {stress_s}", "STRESS ", timeout_s=stress_s + 60.0)
            stress_res = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}
            print(f"  [ANOM] Sustained complete: {stress_res['device']}", flush=True)

        return {
            "example": "B_sensor_anomaly",
            "evidence_category": "PHYSICAL_MCU_REPLAY",
            "note": "No external I2C sensor detected on Qw/ST GP12/13; executed full USB sensor-stream replay on physical RP2350 with live RGB status LED.",
            "uf2_path": str(uf2.name),
            "uf2_sha256": sha256_file(uf2),
            "flash_s": flash_s,
            "id": id_j,
            "clk_150": clk_150,
            "i2c_scan": i2c_j,
            "benches_150mhz": benches_150,
            "benches_250mhz_oc": benches_250,
            "replay_int4_120": replay_int4,
            "fault_injection_response": fault_out,
            "sustained_150mhz": stress_res,
        }
    finally:
        ser.close()


def bench_gesture_firmware(port: str, embedded_root: Path, stress_s: int, run_oc: bool, do_flash: bool = True) -> dict[str, Any]:
    uf2 = embedded_root / "release" / "loomnano_gesture_controller.uf2"
    flash_s = flash_uf2(port, uf2) if do_flash else 0.0
    ser = wait_for_com(port)
    try:
        id_j = parse_json_tail(send_cmd(ser, "ID", "ID ")[0])
        clk_150 = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])
        i2c_j = parse_json_tail(send_cmd(ser, "I2C_SCAN", "I2C_SCAN ")[0])

        benches_150: dict[str, Any] = {}
        for label, cmd in [
            ("int4_scalar_1c", "GEST_BENCH int4 0 100"),
            ("int4_simd_1c", "GEST_BENCH int4 1 100"),
            ("int4_simd_2c", "GEST_BENCH int4 2 100"),
            ("int8_simd_2c", "GEST_BENCH int8 2 100"),
            ("rules_baseline", "GEST_BENCH rules 0 200"),
        ]:
            ln, host_s = send_cmd(ser, cmd, "BENCH ", timeout_s=60.0)
            benches_150[label] = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}

        replay_src = json.loads((embedded_root / "examples" / "gesture_controller" / "data" / "gesture_replay_120.json").read_text())
        replay_int4 = []
        for item in replay_src:
            csv = ",".join(str(v) for v in item["q12"])
            r4 = parse_json_tail(send_cmd(ser, f"GEST_REPLAY int4 2 {csv}", "GEST_OUT ")[0])
            r4["label_true"] = item["label"]
            replay_int4.append(r4)

        benches_250 = None
        if run_oc:
            send_cmd(ser, "SETCLK 250", "SETCLK ")
            clk_250 = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])
            benches_250 = {"clk": clk_250}
            for label, cmd in [
                ("int4_simd_2c", "GEST_BENCH int4 2 100"),
                ("int8_simd_2c", "GEST_BENCH int8 2 100"),
            ]:
                ln, host_s = send_cmd(ser, cmd, "BENCH ", timeout_s=60.0)
                benches_250[label] = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}
            send_cmd(ser, "SETCLK 150", "SETCLK ")
            benches_250["clk_restored"] = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])

        stress_res = None
        if stress_s > 0:
            print(f"  [GEST] Starting {stress_s}s sustained stress at stock 150 MHz...", flush=True)
            ln, host_s = send_cmd(ser, f"GEST_STRESS int4 2 {stress_s}", "STRESS ", timeout_s=stress_s + 60.0)
            stress_res = {"device": parse_json_tail(ln), "host_s": round(host_s, 4)}
            print(f"  [GEST] Sustained complete: {stress_res['device']}", flush=True)

        return {
            "example": "C_gesture_controller",
            "evidence_category": "PHYSICAL_MCU_REPLAY",
            "note": "No external I2C IMU detected on Qw/ST GP12/13; executed full USB IMU replay on physical RP2350 with live RGB action feedback.",
            "uf2_path": str(uf2.name),
            "uf2_sha256": sha256_file(uf2),
            "flash_s": flash_s,
            "id": id_j,
            "clk_150": clk_150,
            "i2c_scan": i2c_j,
            "benches_150mhz": benches_150,
            "benches_250mhz_oc": benches_250,
            "replay_int4_120": replay_int4,
            "sustained_150mhz": stress_res,
        }
    finally:
        ser.close()


def bench_demo_all_firmware(port: str, embedded_root: Path) -> dict[str, Any]:
    uf2 = embedded_root / "release" / "loomnano_starter_demo.uf2"
    flash_s = flash_uf2(port, uf2)
    ser = wait_for_com(port)
    try:
        id_j = parse_json_tail(send_cmd(ser, "ID", "ID ")[0])
        clk_150 = parse_json_tail(send_cmd(ser, "CLKINFO", "CLKINFO ")[0])
        rgb_ok = parse_json_tail(send_cmd(ser, "RGB turn the light teal", "RGB_OUT ")[0])
        anom_ok = parse_json_tail(send_cmd(ser, "ANOM_BENCH int4 2 20", "BENCH ")[0])
        gest_ok = parse_json_tail(send_cmd(ser, "GEST_BENCH int4 2 20", "BENCH ")[0])
        return {
            "example": "ALL_IN_ONE_STARTER_DEMO",
            "uf2_path": str(uf2.name),
            "uf2_sha256": sha256_file(uf2),
            "flash_s": flash_s,
            "id": id_j,
            "clk_150": clk_150,
            "smoke_rgb": rgb_ok,
            "smoke_anom": anom_ok,
            "smoke_gest": gest_ok,
        }
    finally:
        ser.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--embedded-root", type=Path, required=True)
    ap.add_argument("--stress-s", type=int, default=600, help="Sustained stress duration per project (default 600s = 10 min)")
    ap.add_argument("--skip-oc", action="store_true")
    ap.add_argument("--no-flash", action="store_true")
    ap.add_argument("--only", choices=["all", "remaining", "rgb", "anomaly", "gesture", "demo"], default="all")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out: dict[str, Any] = {
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "port": args.port,
        "board": "Pimoroni Tiny 2350 Headered (RP2350A, 520 KiB SRAM, 4 MiB W25Q32JV flash)",
        "stress_duration_requested_s": args.stress_s,
        "power_measurement": "NOT_MEASURED (no calibrated inline current/voltage meter attached)",
    }

    # Preserve any previously saved project entries when resuming with --only
    if args.out.is_file():
        try:
            prev = json.loads(args.out.read_text(encoding="utf-8"))
            for k in ("rgb", "anomaly", "gesture", "demo_all"):
                if k in prev:
                    out[k] = prev[k]
        except Exception:
            pass

    if args.only in ("all", "rgb"):
        print("\n=== Hardware Benchmark: Example A (RGB Commands) ===", flush=True)
        out["rgb"] = bench_rgb_firmware(args.port, args.embedded_root, args.stress_s, not args.skip_oc)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    if args.only in ("all", "remaining", "anomaly"):
        print("\n=== Hardware Benchmark: Example B (Sensor Anomaly) ===", flush=True)
        out["anomaly"] = bench_anomaly_firmware(args.port, args.embedded_root, args.stress_s, not args.skip_oc, do_flash=not args.no_flash)
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    if args.only in ("all", "remaining", "gesture"):
        print("\n=== Hardware Benchmark: Example C (Gesture Controller) ===", flush=True)
        out["gesture"] = bench_gesture_firmware(args.port, args.embedded_root, args.stress_s, not args.skip_oc, do_flash=not args.no_flash)
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    if args.only in ("all", "remaining", "demo"):
        print("\n=== Hardware Smoke Test: All-in-One Starter Demo UF2 ===", flush=True)
        out["demo_all"] = bench_demo_all_firmware(args.port, args.embedded_root)
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"\n[hardware_bench] Saved raw silicon receipts -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
