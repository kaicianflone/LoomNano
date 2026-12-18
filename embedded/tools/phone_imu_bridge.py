#!/usr/bin/env python3
# Copyright 2026 Kai Cianflone, to the extent of rights held.
# SPDX-License-Identifier: Apache-2.0
"""Android / iPhone IMU Bridge for the LoomNano Embedded Starter Kit (RP2350).

Streams real 3-axis accelerometer data from an Android or iPhone into a
USB-connected Pimoroni Tiny 2350 running Example B (Sensor Anomaly), Example C
(Gesture Controller), or the All-in-One Starter Demo — OR records real labeled
sessions to .npz for local retraining.

Supported phone inputs (no paid apps, works on both iOS and Android):
  1. --source adb (zero-install Android USB): reads live timestamped accelerometer
     events directly from `adb shell dumpsys sensorservice` (e.g., 50 Hz LSM6DSOTR).
  2. --source sensor-logger: Sensor Logger app HTTP Push (JSON) over local Wi-Fi
     or Android USB (`adb reverse tcp:8765 tcp:8765`).
  3. --source phyphox: phyphox app Remote Access HTTP polling (`/get?accX&accY&accZ`).
  4. --source udp: Raw UDP packets (`ax,ay,az` CSV or `{"x":..,"y":..,"z":..}` JSON).

Evidence category note:
  Live inference through this bridge exercises real physical phone MEMS data
  and real RP2350 silicon inference + RGB LED output, bridged over host USB
  serial. Logs are explicitly tagged `PHYSICAL_MCU_PHONE_BRIDGE` (distinct from
  direct on-board Qw/ST I2C `PHYSICAL_MCU_LIVE`).
"""
from __future__ import annotations

import argparse
import collections
import http.server
import json
import math
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

try:
    import numpy as np
except ImportError:  # Optional for pure-stdlib live streaming on Windows
    np = None  # type: ignore[assignment]

G_MSS = 9.80665
Q12_SCALE = 4096.0
WINDOW_LEN = 32
DEFAULT_STRIDE = 8
EVIDENCE_TAG = "PHYSICAL_MCU_PHONE_BRIDGE"


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def to_g_units(sample_xyz: tuple[float, float, float], units: str) -> tuple[float, float, float]:
    """Convert raw 3-axis accelerometer reading to standard gravity (g) units."""
    if units == "g":
        return (float(sample_xyz[0]), float(sample_xyz[1]), float(sample_xyz[2]))
    if units == "ms2":
        return (
            float(sample_xyz[0]) / G_MSS,
            float(sample_xyz[1]) / G_MSS,
            float(sample_xyz[2]) / G_MSS,
        )
    raise ValueError(f"Unsupported units {units!r}; expected 'ms2' or 'g'")


def window_to_q12_csv(window_g: Sequence[Sequence[float]]) -> str:
    """Convert a (32, 3) float sequence/array in g units into 96 clamped Q12 integers."""
    rows = window_g.tolist() if hasattr(window_g, "tolist") else [list(r) for r in window_g]
    if len(rows) != WINDOW_LEN or any(len(r) != 3 for r in rows):
        raise ValueError(f"Expected shape ({WINDOW_LEN}, 3), got len={len(rows)}")
    vals: list[str] = []
    for r in rows:
        for x in r:
            fx = float(x)
            if not math.isfinite(fx):
                raise ValueError("Non-finite accelerometer sample detected")
            q = int(round(fx * Q12_SCALE))
            if q < -32768:
                q = -32768
            elif q > 32767:
                q = 32767
            vals.append(str(q))
    return ",".join(vals)


def build_replay_command(
    task: str,
    window_g: Sequence[Sequence[float]],
    model: str = "int4",
    exec_mode: int = 2,
) -> str:
    """Format the exact serial command accepted by starter_kit_main.c."""
    if task == "anomaly":
        prefix = "ANOM_REPLAY"
    elif task == "gesture":
        prefix = "GEST_REPLAY"
    else:
        raise ValueError(f"Unknown task {task!r}; expected 'anomaly' or 'gesture'")
    csv = window_to_q12_csv(window_g)
    return f"{prefix} {model} {int(exec_mode)} {csv}"


def parse_sensor_logger_payload(body: bytes, units: str = "ms2") -> list[tuple[float, float, float]]:
    """Parse Sensor Logger (iOS/Android) HTTP Push JSON into (ax, ay, az) g-unit samples."""
    obj = json.loads(body.decode("utf-8"))
    items = obj.get("payload", obj) if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        return []
    out: list[tuple[float, float, float]] = []
    # Prefer calibrated accelerometer; fall back to uncalibrated/total if present
    preferred = ("accelerometer", "totalacceleration", "accelerometeruncalibrated")
    by_name: dict[str, list[tuple[float, float, float]]] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).lower().replace("_", "").replace(" ", "")
        vals = entry.get("values")
        if not isinstance(vals, dict):
            continue
        if all(k in vals for k in ("x", "y", "z")):
            try:
                xyz = (float(vals["x"]), float(vals["y"]), float(vals["z"]))
            except (TypeError, ValueError):
                continue
            by_name.setdefault(name, []).append(to_g_units(xyz, units))
    for key in preferred:
        if key in by_name:
            return by_name[key]
    for samples in by_name.values():
        out.extend(samples)
    return out


def parse_phyphox_payload(body: bytes, units: str = "ms2") -> tuple[float, float, float] | None:
    """Parse phyphox `/get?accX&accY&accZ` JSON into a single (ax, ay, az) g-unit sample."""
    obj = json.loads(body.decode("utf-8"))
    buf = obj.get("buffer", {}) if isinstance(obj, dict) else {}
    vals = []
    for key in ("accX", "accY", "accZ"):
        sub = buf.get(key, {})
        arr = sub.get("buffer", []) if isinstance(sub, dict) else []
        if not arr or arr[-1] is None:
            return None
        vals.append(float(arr[-1]))
    return to_g_units((vals[0], vals[1], vals[2]), units)


def parse_udp_packet(packet: bytes, units: str = "ms2") -> tuple[float, float, float] | None:
    """Parse a single UDP packet as JSON (`x,y,z`) or CSV (`ax,ay,az`)."""
    txt = packet.decode("utf-8", errors="ignore").strip()
    if not txt:
        return None
    if txt.startswith("{"):
        obj = json.loads(txt)
        if all(k in obj for k in ("x", "y", "z")):
            return to_g_units((float(obj["x"]), float(obj["y"]), float(obj["z"])), units)
        return None
    parts = [p.strip() for p in txt.replace(";", ",").split(",") if p.strip()]
    if len(parts) >= 3:
        # Take the last 3 numeric values (handles optional leading timestamp or sensor ID)
        nums = [float(p) for p in parts[-3:]]
        return to_g_units((nums[0], nums[1], nums[2]), units)
    return None


ADB_EVENT_RE = re.compile(
    r"\(ts=([0-9.]+)[^)]*\)\s*([+-]?[0-9.]+)\s*,\s*([+-]?[0-9.]+)\s*,\s*([+-]?[0-9.]+)"
)


def parse_adb_sensorservice(text: str, units: str = "ms2") -> tuple[str, list[tuple[float, tuple[float, float, float]]]]:
    """Parse `adb shell dumpsys sensorservice` accelerometer ring buffer.

    Returns (sensor_name, [(ts_s, (ax_g, ay_g, az_g)), ...]) sorted ascending by timestamp.
    """
    sensor_name = "Android Accelerometer"
    lines = text.splitlines()
    collecting = False
    events: list[tuple[float, tuple[float, float, float]]] = []
    for ln in lines:
        low = ln.lower()
        if "accelerometer" in low and "linear" not in low and "last " in low and "events" in low:
            sensor_name = ln.split(":", 1)[0].strip()
            collecting = True
            events = []
            continue
        if collecting:
            m = ADB_EVENT_RE.search(ln)
            if m:
                ts = float(m.group(1))
                xyz = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
                events.append((ts, to_g_units(xyz, units)))
            elif events and ln.strip() and not ln.startswith("\t") and not ln.startswith(" "):
                break
    events.sort(key=lambda item: item[0])
    return sensor_name, events


def run_adb_poller(
    adb_bin: str,
    poll_s: float,
    units: str,
    on_sample: Callable[[tuple[float, float, float]], None],
    stop_event: threading.Event,
    duration_s: float = 0.0,
) -> None:
    """Poll `adb shell dumpsys sensorservice` and emit deduplicated live accelerometer samples."""
    exe = adb_bin or shutil.which("adb") or "adb"
    subprocess.run([exe, "start-server"], capture_output=True, timeout=10.0, check=False)
    last_ts = -1.0
    announced = False
    t_loop = time.perf_counter()
    print(f"[ADB] Polling Android USB accelerometer via `{exe}` every {poll_s*1000:.0f} ms (units={units})", flush=True)
    while not stop_event.is_set():
        if duration_s > 0 and (time.perf_counter() - t_loop) >= duration_s:
            stop_event.set()
            break
        t0 = time.perf_counter()
        try:
            res = subprocess.run(
                [exe, "shell", "dumpsys sensorservice | grep -A 52 'Accelerometer: last'"],
                capture_output=True, text=True, timeout=6.0, check=True,
            )
            sname, evs = parse_adb_sensorservice(res.stdout, units=units)
            if not announced and evs:
                print(f"[ADB] Locked onto physical sensor: {sname} ({len(evs)} buffered events)", flush=True)
                announced = True
            for ts, sample_g in evs:
                if ts > last_ts:
                    last_ts = ts
                    on_sample(sample_g)
                    if stop_event.is_set():
                        break
        except Exception as exc:
            print(f"[ADB] poll retry: {exc}", flush=True)
            time.sleep(0.3)
        dt = time.perf_counter() - t0
        if dt < poll_s and not stop_event.is_set():
            time.sleep(poll_s - dt)


class SlidingWindowProcessor:
    """Buffers incoming 3-axis g samples and emits (32, 3) windows every `stride` samples."""

    def __init__(
        self,
        window_len: int = WINDOW_LEN,
        stride: int = DEFAULT_STRIDE,
        axis_map: tuple[int, int, int] = (0, 1, 2),
        axis_signs: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.window_len = window_len
        self.stride = stride
        self.axis_map = axis_map
        self.axis_signs = axis_signs
        self.buf: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=window_len)
        self.since_emit = 0
        self.total_samples = 0

    def push(self, sample_g: tuple[float, float, float]):
        mapped = (
            sample_g[self.axis_map[0]] * self.axis_signs[0],
            sample_g[self.axis_map[1]] * self.axis_signs[1],
            sample_g[self.axis_map[2]] * self.axis_signs[2],
        )
        self.buf.append(mapped)
        self.total_samples += 1
        self.since_emit += 1
        if len(self.buf) == self.window_len and self.since_emit >= self.stride:
            self.since_emit = 0
            return np.asarray(self.buf, dtype=np.float32) if np is not None else list(self.buf)
        return None


class RP2350SerialClient:
    """Chunked USB CDC serial client matching Tiny 2350 RX buffer discipline."""

    def __init__(self, port: str, baud: int = 115200, timeout: float = 5.0) -> None:
        import serial  # Imported lazily so unit tests run without pyserial hardware

        self.port = port
        self.ser = serial.Serial(port, baud, timeout=timeout)
        self.ser.dtr = True
        time.sleep(0.2)
        self.ser.write(b"\n")
        time.sleep(0.15)
        self.ser.reset_input_buffer()

    def close(self) -> None:
        self.ser.close()

    def send_command(self, cmd: str, expect_prefix: str) -> dict:
        data = (cmd + "\n").encode("ascii")
        t0 = time.perf_counter()
        for off in range(0, len(data), 48):
            self.ser.write(data[off : off + 48])
            self.ser.flush()
            if len(data) > 64:
                time.sleep(0.001)
        while True:
            raw = self.ser.readline()
            if not raw:
                raise TimeoutError(f"Timeout waiting for {expect_prefix!r} on {self.port}")
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith(expect_prefix):
                brace = line.find("{")
                payload = json.loads(line[brace:]) if brace >= 0 else {"raw": line}
                payload["host_roundtrip_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                payload["evidence_category"] = EVIDENCE_TAG
                return payload
            if line.startswith("ERR_"):
                raise RuntimeError(f"RP2350 returned error: {line}")


def run_sensor_logger_server(
    host: str,
    http_port: int,
    units: str,
    on_sample: Callable[[tuple[float, float, float]], None],
    stop_event: threading.Event,
) -> None:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b""
            try:
                samples = parse_sensor_logger_payload(body, units=units)
                for s in samples:
                    on_sample(s)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            except Exception as exc:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(f'{{"error":{json.dumps(str(exc))}}}'.encode("utf-8"))

        def log_message(self, fmt: str, *args: object) -> None:
            return  # Suppress per-POST noise

    srv = http.server.ThreadingHTTPServer((host, http_port), Handler)
    srv.timeout = 0.25
    ip = get_local_ip()
    print(f"[Sensor Logger] Listening on http://{ip}:{http_port}/data (units={units})", flush=True)
    print(f"  -> iOS/Android Wi-Fi: set Sensor Logger Push URL to http://{ip}:{http_port}/data (50 Hz)", flush=True)
    print(f"  -> Android USB option: run `adb reverse tcp:{http_port} tcp:{http_port}` and push to http://127.0.0.1:{http_port}/data", flush=True)
    try:
        while not stop_event.is_set():
            srv.handle_request()
    finally:
        srv.server_close()


def run_phyphox_poller(
    base_url: str,
    hz: float,
    units: str,
    on_sample: Callable[[tuple[float, float, float]], None],
    stop_event: threading.Event,
) -> None:
    url = base_url.rstrip("/") + "/get?accX&accY&accZ"
    period = 1.0 / max(1.0, hz)
    print(f"[phyphox] Polling {url} at {hz:.1f} Hz (units={units})", flush=True)
    while not stop_event.is_set():
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                sample = parse_phyphox_payload(resp.read(), units=units)
                if sample is not None:
                    on_sample(sample)
        except Exception as exc:
            print(f"[phyphox] poll retry: {exc}", flush=True)
            time.sleep(0.25)
        dt = time.perf_counter() - t0
        if dt < period:
            time.sleep(period - dt)


def run_udp_listener(
    host: str,
    udp_port: int,
    units: str,
    on_sample: Callable[[tuple[float, float, float]], None],
    stop_event: threading.Event,
) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, udp_port))
    sock.settimeout(0.25)
    ip = get_local_ip()
    print(f"[UDP] Listening on {ip}:{udp_port} (CSV `ax,ay,az` or JSON `x,y,z`, units={units})", flush=True)
    try:
        while not stop_event.is_set():
            try:
                pkt, _ = sock.recvfrom(4096)
            except socket.timeout:
                continue
            sample = parse_udp_packet(pkt, units=units)
            if sample is not None:
                on_sample(sample)
    finally:
        sock.close()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Stream live Android/iPhone 3-axis accelerometer data to RP2350 or record sessions."
    )
    ap.add_argument("--mode", choices=["live", "record"], default="live")
    ap.add_argument("--task", choices=["anomaly", "gesture"], default="gesture")
    ap.add_argument("--source", choices=["adb", "sensor-logger", "phyphox", "udp"], default="sensor-logger")
    ap.add_argument("--adb-bin", default="", help="Path to adb executable (auto-detected from PATH if empty)")
    ap.add_argument("--adb-poll-s", type=float, default=0.16, help="ADB sensorservice poll interval in seconds")
    ap.add_argument("--units", choices=["ms2", "g"], default="ms2", help="Incoming phone accelerometer units")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--udp-port", type=int, default=8765)
    ap.add_argument("--phyphox-url", default="http://192.168.1.100:8080")
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    ap.add_argument("--port", default="COM9", help="RP2350 USB serial port (e.g. COM9 or /dev/ttyACM0)")
    ap.add_argument("--model", default="int4", help="int4, int8, ewma (anomaly), or rules (gesture)")
    ap.add_argument("--exec-mode", type=int, default=2, choices=[0, 1, 2], help="0=scalar 1C, 1=SIMD 1C, 2=SIMD 2C")
    ap.add_argument("--duration-s", type=float, default=0.0, help="Stop automatically after N seconds (0=Ctrl-C)")
    ap.add_argument("--label", default="normal", help="Session label when --mode record")
    ap.add_argument("--out", type=Path, default=None, help="Output JSONL (live) or .npz (record)")
    ap.add_argument("--dry-run", action="store_true", help="Do not open serial port; print window stats only")
    args = ap.parse_args()

    proc = SlidingWindowProcessor(window_len=WINDOW_LEN, stride=args.stride)
    stop_event = threading.Event()
    recorded_samples: list[tuple[float, float, float]] = []
    recorded_ts: list[float] = []
    log_f = None
    client: RP2350SerialClient | None = None
    lock = threading.Lock()
    t_start: list[float | None] = [None]

    if args.mode == "live" and not args.dry_run:
        client = RP2350SerialClient(args.port)
        id_info = client.send_command("ID", "ID ")
        print(f"[RP2350] Connected on {args.port}: {id_info.get('build_id')} ({EVIDENCE_TAG})", flush=True)
    if args.mode == "live" and args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        log_f = args.out.open("a", encoding="utf-8")

    expect_prefix = "ANOM_OUT " if args.task == "anomaly" else "GEST_OUT "

    def on_sample(sample_g: tuple[float, float, float]) -> None:
        with lock:
            if t_start[0] is None:
                t_start[0] = time.perf_counter()
            now = time.perf_counter() - t_start[0]
            if args.duration_s > 0 and now >= args.duration_s:
                stop_event.set()
                return
            if args.mode == "record":
                recorded_samples.append(sample_g)
                recorded_ts.append(now)
                if len(recorded_samples) % 50 == 0:
                    print(
                        f"[record] label={args.label} samples={len(recorded_samples)} "
                        f"t={now:.1f}s last_g=({sample_g[0]:+.2f},{sample_g[1]:+.2f},{sample_g[2]:+.2f})",
                        flush=True,
                    )
                return

            win = proc.push(sample_g)
            if win is None:
                return
            if args.dry_run or client is None:
                mx = sum(r[0] for r in win) / len(win)
                my = sum(r[1] for r in win) / len(win)
                mz = sum(r[2] for r in win) / len(win)
                print(
                    f"[dry-run] samples={proc.total_samples} win_norm_g={math.sqrt(mx*mx+my*my+mz*mz):.3f}",
                    flush=True,
                )
                return
            cmd = build_replay_command(args.task, win, model=args.model, exec_mode=args.exec_mode)
            res = client.send_command(cmd, expect_prefix)
            res["ts_s"] = round(now, 3)
            res["samples_seen"] = proc.total_samples
            if args.task == "anomaly":
                print(
                    f"[t={now:6.1f}s] ANOM={str(res.get('is_anomaly')):5s} "
                    f"mse_q12={res.get('mse_q12')} thresh={res.get('threshold_q12')} "
                    f"kernel={res.get('kernel_us', 0)/1000:.1f}ms e2e={res.get('host_roundtrip_ms')}ms",
                    flush=True,
                )
            else:
                print(
                    f"[t={now:6.1f}s] GEST={str(res.get('label')):10s} "
                    f"margin_q12={res.get('margin_q12')} "
                    f"kernel={res.get('kernel_us', 0)/1000:.1f}ms e2e={res.get('host_roundtrip_ms')}ms",
                    flush=True,
                )
            if log_f is not None:
                log_f.write(json.dumps(res) + "\n")
                log_f.flush()

    try:
        if args.source == "adb":
            run_adb_poller(args.adb_bin, args.adb_poll_s, args.units, on_sample, stop_event, duration_s=args.duration_s)
        elif args.source == "sensor-logger":
            run_sensor_logger_server(args.host, args.http_port, args.units, on_sample, stop_event)
        elif args.source == "phyphox":
            run_phyphox_poller(args.phyphox_url, args.hz, args.units, on_sample, stop_event)
        else:
            run_udp_listener(args.host, args.udp_port, args.units, on_sample, stop_event)
    except KeyboardInterrupt:
        print("\nStopped by user.", flush=True)
    finally:
        if client is not None:
            client.close()
        if log_f is not None:
            log_f.close()

    if args.mode == "record":
        out_path = args.out or Path(f"phone_{args.task}_{args.label}.npz")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(recorded_samples, dtype=np.float32)
        ts = np.asarray(recorded_ts, dtype=np.float64)
        np.savez(
            out_path,
            samples_g=arr,
            timestamps_s=ts,
            label=np.array(args.label),
            provenance=np.array("PHONE_MEMS_RECORDING"),
            evidence_category=np.array(EVIDENCE_TAG),
            sample_rate_hz=np.array(args.hz, dtype=np.float32),
            window_len=np.array(WINDOW_LEN, dtype=np.int32),
            stride=np.array(args.stride, dtype=np.int32),
        )
        print(f"Saved {len(arr)} samples ({arr.shape}) to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
