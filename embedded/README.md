<!-- Copyright 2026 Kai Cianflone. SPDX-License-Identifier: Apache-2.0 -->

# LoomNano Embedded Starter Kit

A free, reproducible developer starter kit for training, quantizing, flashing, and benchmarking ~100K-parameter AI models on real **RP2350** microcontroller silicon (**Pimoroni Tiny 2350 Headered**, ARM Cortex-M33, 520 KiB SRAM, 4 MiB QSPI flash).

Everything in this kit runs **100% locally and offline**—no cloud spend, no internet API calls, and no proprietary SDK required.

---

## What Is Included

| Component | Path | Purpose |
| :--- | :--- | :--- |
| **5-Minute Quickstart** | [`QUICKSTART.md`](QUICKSTART.md) | Flash a prebuilt UF2 and run your first on-device inference over USB serial |
| **Shared Native C Runtime** | [`runtime/loom_embedded.h`](runtime/loom_embedded.h), [`runtime/loom_embedded.c`](runtime/loom_embedded.c) | Apache-2.0 Q12 fixed-point transformer runtime (`LNEM v1`, CRC-32 checked, zero `malloc`, `SCALAR_1C` / Cortex-M33 `SMLAD` `SIMD_1C` / dual-core `SIMD_2C`, INT4 & INT8) |
| **LoomVerify Adapter Boundary** | [`runtime/loom_verify_adapter.h`](runtime/loom_verify_adapter.h) | Optional read-only C99 contract inspection header for future formal accumulator verification; zero proprietary dependencies |
| **Training & Export CLI** | [`tools/loom_kit/`](tools/loom_kit/) | Seeded dataset generation, PyTorch CPU training, baseline comparison, deterministic INT4/INT8 `.lnem` + C-header export, and host-vs-C parity checks |
| **Example A — RGB Commands** | [`examples/rgb_commands/`](examples/rgb_commands/README.md) | Offline English command parser driving the Tiny 2350 onboard RGB LED (`100,962` params, `65.9 KB` INT4) — **validated `PHYSICAL_MCU_LIVE`** |
| **Example B — Sensor Anomaly** | [`examples/sensor_anomaly/`](examples/sensor_anomaly/README.md) | Next-step temporal transformer flagging spikes, drift, flatlines, and pattern shifts (`96,131` params, `56.2 KB` INT4) — **validated `PHYSICAL_MCU_REPLAY`** |
| **Example C — Gesture Controller** | [`examples/gesture_controller/`](examples/gesture_controller/README.md) | Trainable 3-axis accelerometer gesture classifier + live 6th-class (`+WAVE`) customization demo (`96,261` params, `56.4 KB` INT4) — **validated `PHYSICAL_MCU_REPLAY`** |
| **Firmware & Release UF2s** | [`firmware/`](firmware/), [`release/`](release/README.md) | Pico SDK CMake/Ninja firmware + 4 stock-150 MHz UF2 binaries with `SHA256SUMS.txt` and recovery instructions |
| **Benchmarks & Scorecards** | [`benchmarks/SCORECARD.md`](benchmarks/SCORECARD.md), [`benchmarks/COMPARISON_REPORT.md`](benchmarks/COMPARISON_REPORT.md) | Raw JSON logs, linker-map memory ledger, 10-min sustained stress logs, warm iteration timing, and honest baseline comparisons |
| **Docs & Guides** | [`docs/`](docs/) | Pinout & wiring, Android/iPhone IMU bridge, training methodology, provenance & licenses, and release boundary summary |

---

## Headline Measured Results (Physical Pimoroni Tiny 2350 @ Stock 150 MHz)

All silicon latency figures below were measured on physical RP2350A boards at stock **150 MHz** (`QMI CLKDIV=3`, 50 MHz QSPI flash, `0` heap allocations, `360/360` bit-exact parity against the host fixed-point reference). Power/energy is `NOT_MEASURED` (no calibrated inline meter attached).

| Project | Evidence Category | Params / INT4 Size | Task Quality (Held-Out INT4) | 150 MHz INT4 SIMD 2C Latency (p50 / p95) | 10-Min Sustained Stress (150 MHz) | Linker Flash / Static SRAM |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: |
| **Baseline 100K Digit Self-Test** | `PHYSICAL_MCU_REPLAY` | `98,112` / `~49 KB` | `500/500` exact (`CRC 0xb3c7f039`) | `616.33 tok/s` mixed; `588.55 tok/s` decode excl. 1st | Reconciled against Dec 17, 2026 audit | Existing audit firmware |
| **Ex A: RGB Commands** | `PHYSICAL_MCU_LIVE` | `100,962` / `65.9 KB` | Challenge `98.85%` (86/87), `3.03%` FAR; Synth Test `81.87%`, `7.33%` FAR | Bench `60.64 / 105.03 ms` (`15.12 dec/s`); Challenge E2E `49.67 / 91.66 ms` | `600.42 s`, `9,080` reqs, `0` CRC err, `0` misses (>250 ms) | `314.9 KB` (7.51%) / `101.0 KB` (18.96%) |
| **Ex B: Sensor Anomaly** | `PHYSICAL_MCU_REPLAY` | `96,131` / `56.2 KB` | `0.9643` AUROC, `24/24` (100%) event recall, `0/564` normal FA | `104.00 / 104.22 ms` (`9.62 dec/s`); E2E `104.19 / 104.35 ms` | `600.19 s`, `5,772` windows, `0` CRC err, `0` misses (>160 ms) | `292.9 KB` (6.98%) / `101.9 KB` (19.13%) |
| **Ex C: Gesture Controller** | `PHYSICAL_MCU_REPLAY` | `96,261` / `56.4 KB` | `1.0000` macro-F1 (5-class & `+WAVE` 6-class), `150/150` unk rej | `122.28 / 122.38 ms` (`8.19 dec/s`); E2E `122.09 / 122.71 ms` | `600.16 s`, `4,915` windows, `0` CRC err, `0` misses (>160 ms) | `296.4 KB` (7.07%) / `103.1 KB` (19.37%) |
| **All-in-One Starter Demo** | `PHYSICAL_MCU_LIVE` (A) + `REPLAY` (B/C) | All 3 INT4 models | Smoke-verified across all 3 models (`0` errors) | Matches standalone per-example timings | Boot + smoke verified (`1,284–1,308 B` Core 0 stack peak) | `328.4 KB` (7.83%) / `109.1 KB` (20.49%) |

> **Developer Iteration Speed (3 warm cycles on Host CPU + physical RP2350):**
> Median **27.86 s** end-to-end (range `26.95–30.83 s`) covering data generation (`0.021 s`), 25-epoch CPU training (`14.988 s`), validation (`0.118 s`), INT4 export (`0.036 s`), Ninja rebuild (`0.401 s`), BOOTSEL UF2 flash (`7.922 s`), and first verified decision over USB serial (`0.983 s`).

---

## Visual Summaries (Generated from Raw Benchmark JSON)

### Physical RP2350 Inference Latency Across Kernels, Precision & Clocks
![RP2350 Inference Latency](benchmarks/charts/silicon_latency_150mhz.png)

### Quality vs. Classical & Neural Baselines
![Quality Comparison](benchmarks/charts/quality_vs_baselines.png)

### Developer Iteration Speed & Memory Footprint
![Iteration Speed Breakdown](benchmarks/charts/iteration_speed_breakdown.png)

---

## Honest Scope, Baselines & Limitations

1. **Where simpler baselines win:**
   - On **Example A**, the deterministic C command grammar runs in `0.16 ms` (`~430×` faster than INT4 SIMD 2C) with `0.0%` false activation, though it misses `27.6%` of typos and paraphrases on the manual challenge set (`72.41%` vs LoomNano `98.85%`). On the disjoint-template synthetic test split, host TF-IDF char n-gram logistic regression (`93.60%` exact) outperforms LoomNano (`81.87%`), though with higher FAR (`15.33%` vs `7.33%`).
   - On **Example C**, hand-written threshold rules tie LoomNano (`1.0000` macro-F1) on the 5 base synthetic gestures while running in `0.01 ms`. LoomNano's value is user-trainable customization: adding a 6th gesture (`+WAVE`) retrains and exports to INT4 in `37.70 s` with `1.0000` macro-F1 and zero manual feature engineering.
   - On **Example B**, LoomNano INT4 (`0.9643` AUROC, `24/24` recall, `0` false alarms) decisively outperforms MAD (`0.6245`, `13/24`), EWMA+CUSUM (`0.7306`, `18/24` — misses `0/6` in-amplitude `pattern_shift` anomalies), and a larger 115.6K-parameter GRU (`0.9360`, `22/24`, `1` false alarm).
2. **Missing live external IMU:** No I2C accelerometer breakout was attached during bench validation (`I2C_SCAN` returned `0` devices on Qw/ST GP12/GP13). Examples B and C are therefore labeled `PHYSICAL_MCU_REPLAY` (real RP2350 execution + USB sensor-stream replay). Live physical IMU accuracy remains `NOT_RUN` until a Qw/ST IMU breakout (e.g., LIS3DH or LSM6DSO) is connected; see [`docs/WIRING_AND_HARDWARE.md`](docs/WIRING_AND_HARDWARE.md).
3. **Safety & verification boundary:** This starter kit is an **educational developer tool only**—not designed, tested, or certified for safety-critical, medical, industrial fault-protection, or life-safety monitoring. Formal accumulator range admission, overflow proofs, and verified commercial hardware backends remain the responsibility of **LoomVerify** (kept cleanly separated via [`runtime/loom_verify_adapter.h`](runtime/loom_verify_adapter.h)). Public release UF2 binaries boot at stock **150 MHz** and disable experimental overclocking by default.

---

## Quick Commands

```bash
# 1. Install host Python dependencies (CPU-only PyTorch works cleanly)
python3 -m venv .venv && source .venv/bin/activate
pip install -r embedded/requirements.txt

# 2. Run host unit tests and C11 ASan/UBSan runtime self-test
pytest -q embedded/tests/test_kit_unit.py
gcc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    embedded/runtime/loom_embedded.c embedded/tests/test_runtime_c.c -lm -o /tmp/test_runtime_c
/tmp/test_runtime_c selftest

# 3. Retrain all three examples + baselines + export INT4/INT8
PYTHONPATH=embedded/tools python -m loom_kit.train_all --embedded-root embedded

# 4. Talk to a flashed Pimoroni Tiny 2350 over USB serial
python embedded/tools/serial_cli.py --port COM9
```

For full flashing, Pico SDK CMake/Ninja build instructions, and recovery steps, see [`QUICKSTART.md`](QUICKSTART.md) and [`release/README.md`](release/README.md).

---

## License, Provenance & Trademarks

Copyright 2026 Kai Cianflone, to the extent of rights held. Original starter kit code, scripts, and reference models are licensed under **Apache-2.0** (`LICENSE`). The source was prepared with AI assistance. Compiled `.uf2` firmware images statically link third-party libraries (Raspberry Pi Pico SDK BSD-3-Clause, TinyUSB MIT, Newlib, and GCC Runtime Library Exception 3.1)—see [`release/THIRD_PARTY_NOTICES.txt`](release/THIRD_PARTY_NOTICES.txt) and [`docs/PROVENANCE_AND_LICENSES.md`](docs/PROVENANCE_AND_LICENSES.md).

All third-party product and company names (including Raspberry Pi, RP2350, Pimoroni, Tiny 2350, Arm, Cortex, Llama, and PyTorch) are trademarks of their respective owners; references denote compatibility or comparison only and imply no endorsement.
