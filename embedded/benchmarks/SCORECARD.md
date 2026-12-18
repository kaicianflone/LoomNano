<!-- Copyright 2026 Kai Cianflone. SPDX-License-Identifier: Apache-2.0 -->

# LoomNano Embedded Starter Kit — Hardware & Host Scorecard

**Target silicon:** Two physical **Pimoroni Tiny 2350 Headered** boards (`RP2350A`, dual ARM Cortex-M33, 520 KiB SRAM, 4 MiB Winbond W25Q32JV QSPI flash, USB-C, active-low RGB LED on GP18/GP19/GP20, Qw/ST I2C0 on GP12/GP13).  
**Primary raw receipts:**
- [`baseline_100k_reconciliation.json`](baseline_100k_reconciliation.json)
- [`host_training_eval_summary.json`](host_training_eval_summary.json)
- [`silicon_benchmarks_raw.json`](silicon_benchmarks_raw.json)
- [`memory_linker_ledger.json`](memory_linker_ledger.json)
- [`iteration_speed.json`](iteration_speed.json)

**Evidence category legend:**
- `HOST` — Host CPU execution (PyTorch FP32 or host C11 fixed-point reference)
- `PHYSICAL_MCU_REPLAY` — Real RP2350 silicon running frozen/recorded/synthetic inputs over USB serial or flash tables
- `PHYSICAL_MCU_LIVE` — Real RP2350 silicon driving real physical peripheral I/O (onboard RGB LED)
- `NOT_RUN` — Not executed (e.g., live external I2C IMU without physical breakout)
- `NOT_MEASURED` — Instrumentation unavailable (e.g., inline calibrated power/energy meter)

---

## 0. Prerequisite Hardware Baseline Reconciliation (Released 100K INT4 Digit Suite)

Reconciled once against the December 17, 2026 independent RP2350 audit (`AUDIT_REL_2M_V1`, stock 150 MHz, `fc0=150,000 kHz`, `QMI 0x60007203`, 50 MHz QSPI, die temp `39.37 °C`):

| Metric / Mode | Historical Dec 17, 2026 Audit | Live Replay (`COM8`, Dec 18, 2026) | Delta / Parity | Evidence |
| :--- | :---: | :---: | :---: | :---: |
| **100K INT4 SIMD 2C — 500 held-out prompts (150 MHz)** | `500/500` exact, `CRC 0xb3c7f039` | `500/500` exact, `CRC 0xb3c7f039` | Exact match (`0` diffs) | `PHYSICAL_MCU_REPLAY` |
| **100K INT4 mixed prefill+decode (150 MHz)** | `616.3319 tok/s` | `616.3309 tok/s` (`device_wall 616.25`) | `-0.0002%` | `PHYSICAL_MCU_REPLAY` |
| **100K INT4 decode excl. first token (150 MHz)** | `588.5552 tok/s` | `588.5541 tok/s` (`TTFT 15.72 ms`) | `-0.0002%` | `PHYSICAL_MCU_REPLAY` |
| **100K INT4 Scalar 1C control (100 prompts, 150 MHz)** | — | `100/100` exact, `271.28` mixed / `265.75` dec excl. 1st | Baseline control | `PHYSICAL_MCU_REPLAY` |
| **100K INT4 250 MHz OC (recovered from audit logs)** | `1,027.219` mixed / `980.9256` dec excl. 1st | Reference only (not re-run) | Recovered from audit JSON | Historical receipt |
| **1M INT4 150 MHz / 250 MHz (audit reference)** | `32.54` (`32.42` 10m) / `54.24` (`54.03` 10m) tok/s | Reference only (not re-run) | Different workload | Historical receipt |

**Baseline Milestone Status:** `PASS` (exact 500/500 CRC match and `<0.001%` timing delta at stock 150 MHz).

---

## 1. Master Scorecard — Quality, Latency, Memory, Stress & Iteration

> **Token definitions per project:**
> - **Example A (RGB Commands):** 1 token = 1 lowercase ASCII character (variable prompt length `<=48` chars; 120-prompt manual challenge median 16 chars; fixed 10-prompt bench distribution `p50=60.64 ms`).
> - **Example B (Sensor Anomaly):** 1 sequence step = 1 three-axis sample (`32` steps @ 50 Hz = `640 ms` window, `160 ms` stride). Throughput reported in `windows/s` (`dec/s`), not text tokens/s.
> - **Example C (Gesture Controller):** 1 sequence step = 1 three-axis sample (`32` steps @ 50 Hz = `640 ms` window, `160 ms` stride). Throughput reported in `windows/s` (`dec/s`).

### Example A — Offline Language-Controlled RGB Device (`rgb_commands`)
- **Splits:** Deterministic seeded synthetic corpus (`dataset_sha256: 25916f45...`, disjoint paraphrase families across train/val/test: `750` supported + `150` unknown test) + manually authored 120-prompt held-out challenge (`87` supported + `33` unknown).
- **Selected seed:** `202` (3 matched seeds `101 / 202 / 303`, `2,100` steps each, `82.6–107.1 s` CPU train; challenge FP32 exact `91.95% / 98.85% / 96.55%`, test FP32 exact `72.13% / 80.27% / 72.80%`).
- **Model hashes:** INT4 `f890422711f1d352` (`65,864 B`, `0` py-vs-C diffs, `0` sat clamps), INT8 `dc72e3d7f3b046d7` (`113,480 B`, `0` py-vs-C diffs).
- **Silicon vs Host-Ref Parity:** `120/120` bit-exact (`0` mismatches; `CRC 0x2962cc73` identical across Scalar 1C / SIMD 1C / SIMD 2C).

| Model / Runtime | Prec / Params | Clock / V | Evidence | Challenge Exact / F1 | Test Exact / F1 | Unk Rej / FAR (Chal / Test) | Invalid Out | Kernel p50 / p95 / p99 | E2E p50 / p95 / p99 | Throughput | Flash / SRAM Static | Power | 10-Min Sustained |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LoomNano FP32 (Seed 202)** | FP32 / 100,962 | Host CPU | `HOST` | `98.85%` (86/87) / `0.9847` | `80.27%` / `0.8333` | `96.97%` (`3.03%`) / `92.67%` (`7.33%`) | `0` | — | — | — | — | `NOT_MEASURED` | — |
| **LoomNano INT4 SIMD 2C** | INT4 / 100,962 | 150 MHz stock | `PHYSICAL_MCU_LIVE` | `98.85%` (86/87) / `0.9869` | `81.87%` / `0.8486` (`HOST` C) | `96.97%` (`3.03%`) / `92.67%` (`7.33%`) | `0` | Bench `60.64 / 105.03 / 105.06 ms`; Chal `49.60 / 91.59 / 124.03 ms` | Chal `49.67 / 91.66 / 124.10 ms` (`+65 us`) | `15.12 dec/s` | `314,880 B` (7.51%) / `100,972 B` (18.96%) | `NOT_MEASURED` | `600.42 s`, `9,080` reqs, `0` CRC mm, `0` err, `0` misses (>250 ms) |
| **LoomNano INT4 SIMD 1C** | INT4 / 100,962 | 150 MHz stock | `PHYSICAL_MCU_LIVE` | Bit-exact `0x2962cc73` | Same | Same | `0` | Bench `79.23 / 135.87 / 135.89 ms` | — | `11.59 dec/s` | Same | `NOT_MEASURED` | — |
| **LoomNano INT4 Scalar 1C** | INT4 / 100,962 | 150 MHz stock | `PHYSICAL_MCU_LIVE` | Bit-exact `0x2962cc73` | Same | Same | `0` | Bench `114.72 / 191.91 / 191.97 ms` | — | `8.04 dec/s` | Same | `NOT_MEASURED` | — |
| **LoomNano INT8 SIMD 2C** | INT8 / 100,962 | 150 MHz stock | `PHYSICAL_MCU_LIVE` | `98.85%` (86/87) / `0.9847` | `80.13%` / `0.8312` (`HOST` C) | `96.97%` (`3.03%`) / `92.00%` (`8.00%`) | `0` | Bench `107.66 / 177.33 / 177.56 ms` | — | `8.59 dec/s` | Shared UF2 | `NOT_MEASURED` | — |
| **LoomNano INT4 SIMD 2C (OC)** | INT4 / 100,962 | **250 MHz / 1.15 V OC** *(non-stock)* | `PHYSICAL_MCU_LIVE` | Bit-exact `0x2962cc73` | Same | Same | `0` | Bench `36.36 / 63.02 / 63.05 ms` | — | `25.21 dec/s` | Same | `NOT_MEASURED` | Restored to 150 MHz after test |
| **LoomNano INT8 SIMD 2C (OC)** | INT8 / 100,962 | **250 MHz / 1.15 V OC** *(non-stock)* | `PHYSICAL_MCU_LIVE` | Bit-exact `0xcef72368` | Same | Same | `0` | Bench `64.59 / 106.43 / 106.47 ms` | — | `14.32 dec/s` | Same | `NOT_MEASURED` | Restored to 150 MHz after test |
| **Deterministic C Grammar** | Rules | 150 MHz stock | `PHYSICAL_MCU_LIVE` | `72.41%` (63/87) / `0.8244` | `78.53%` / `0.8309` | `100.0%` (`0.0%`) / `100.0%` (`0.0%`) | `0` | Bench `0.16 / 0.22 / 0.24 ms` | `~0.18 ms` | `6,509.57 dec/s` | In firmware | `NOT_MEASURED` | — |
| **TF-IDF Char N-Gram LogReg** | FP64 / sklearn | Host CPU | `HOST` | `93.10%` (81/87) / `0.9471` | `93.60%` / `0.9253` | `93.94%` (`6.06%`) / `84.67%` (`15.33%`) | `0` | — | — | — | Host only | `NOT_MEASURED` | — |
| **Compact 1D-CNN** | FP32 / 75,010 | Host CPU | `HOST` | `91.95%` (80/87) / `0.9549` | `79.60%` / `0.8303` | `93.94%` (`6.06%`) / `85.33%` (`14.67%`) | `0` | — | — | — | Host only | `NOT_MEASURED` | — |

*Note on Example A firmware SHA-256:* Full silicon benchmark + 10-min sustained run executed on `15854f47...` (`stack_peak_b=4,208 B` prior to `noinline` stack-paint fix). The final rebuilt release binary `loomnano_rgb_commands.uf2` (`04416cf8...`) contains the exact same model weights and inference runtime plus the `noinline` stack-paint fix, verified on silicon via `loomnano_starter_demo.uf2` (`043b55ee...`, `stack_peak_b=1,284–1,308 B`).

**Example A Milestone Verdict:**
- **Hardware / Runtime / Latency (`p95 = 91.66–105.03 ms < 250 ms`), 0 invalid HW commands, Manual Challenge Exact (`98.85% >= 95%`):** `PASS`
- **Exploratory FAR (`<=1%`) & Synthetic Disjoint-Template Test (`>=95%`):** `REVISE` (`3.03%` challenge FAR / `7.33%` test FAR, `81.87%` disjoint test exact; requires margin/abstention refinement—see `COMPARISON_REPORT.md`).

---

### Example B — Learn Normal Sensor Behavior (`sensor_anomaly`)
- **Splits:** Session-disjoint synthetic 3-axis tabletop vibration traces @ 50 Hz (`32`-sample / `640 ms` windows, `160 ms` stride). Validation (`12` anomaly events, `282` normal windows = `48 s`) used exclusively to select threshold (`0.09717` INT4). Test: `24` anomaly events (`6` each of `spike`, `drift`, `flatline`, `pattern_shift`) + `564` normal windows (`96.0 s` normal bench replay).
- **Selected seed:** `101` (3 matched seeds `101 / 202 / 303`, `350` steps each, `10.1–13.0 s` CPU train; FP32 test AUROC `0.9693 / 0.9838 / 0.9627`, all `24/24` event recall, `0/564` FA).
- **Model hashes:** INT4 `fef22924e82cd939` (`56,164 B`, `0` py-vs-C diffs, `max_sat_clamps=4` bounded), INT8 `7e435168990fb848` (`103,780 B`, `0` py-vs-C diffs).
- **Silicon vs Host-Ref Parity:** `120/120` replay windows bit-exact (`0` mismatches; `TP=55, FP=0, TN=60, FN=5`; fault-injection out-of-range sample cleanly rejected with `ERR_INFER -10`).

| Model / Runtime | Prec / Params | Clock / V | Evidence | AUROC / AUPRC | Event Recall (Breakdown) | Normal FA (96 s Replay*) | Detection Delay (Window + Infer) | Kernel p50 / p95 / p99 | E2E p50 / p95 / p99 | Throughput | Flash / SRAM / Stack Peak | Power | 10-Min Sustained |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LoomNano FP32 (Seed 101)** | FP32 / 96,131 | Host CPU | `HOST` | `0.9693 / 0.9493` | `24/24` (100%: 6/6 all 4 kinds) | `0/564` (0.0/hr*) | `0.767 s` window | — | — | — | — | `NOT_MEASURED` | — |
| **LoomNano INT4 SIMD 2C** | INT4 / 96,131 | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | `0.9643 / 0.9471` (`HOST` C, 120/120 silicon bit-exact) | `24/24` (100%: 6/6 spike, drift, flatline, pattern_shift) | `0/564` (0.0/hr*) | `0.773 s` window + `0.104 s` infer = `0.877 s` | `104.00 / 104.22 / 104.27 ms` | `104.19 / 104.35 / 104.43 ms` (`+156 us`) | `9.62 win/s` | `292,864 B` (6.98%) / `101,876 B` (19.13%) / `1,276 B` | `NOT_MEASURED` | `600.19 s`, `5,772` win, `0` CRC mm, `0` err, `0` misses (>160 ms) |
| **LoomNano INT4 SIMD 1C** | INT4 / 96,131 | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | Bit-exact `0xe44a538b` | Same | Same | — | `138.61 / 138.84 / 138.88 ms` | — | `7.22 win/s` | Same | `NOT_MEASURED` | — |
| **LoomNano INT4 Scalar 1C** | INT4 / 96,131 | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | Bit-exact `0xe44a538b` | Same | Same | — | `198.85 / 199.09 / 199.11 ms` | — | `5.03 win/s` | Same | `NOT_MEASURED` | — |
| **LoomNano INT8 SIMD 2C** | INT8 / 96,131 | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | `0.9665 / 0.9479` (`HOST` C) | `24/24` (100%) | `0/564` (0.0/hr*) | `0.773 s` + `0.181 s` | `181.30 / 181.66 / 181.78 ms` | — | `5.52 win/s` | Shared UF2 | `NOT_MEASURED` | — |
| **LoomNano INT4 SIMD 2C (OC)** | INT4 / 96,131 | **250 MHz / 1.15 V OC** *(non-stock)* | `PHYSICAL_MCU_REPLAY` | Bit-exact `0xe44a538b` | Same | Same | — | `62.41 / 62.53 / 62.56 ms` | — | `16.03 win/s` | Same | `NOT_MEASURED` | Restored to 150 MHz after test |
| **LoomNano INT8 SIMD 2C (OC)** | INT8 / 96,131 | **250 MHz / 1.15 V OC** *(non-stock)* | `PHYSICAL_MCU_REPLAY` | Bit-exact `0xebfaba11` | Same | Same | — | `108.79 / 108.97 / 109.07 ms` | — | `9.19 win/s` | Same | `NOT_MEASURED` | Restored to 150 MHz after test |
| **EWMA + CUSUM (On-Target C)** | Fixed rules | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | `0.7306 / 0.5773` | `18/24` (75%: misses `0/6` `pattern_shift`) | `0/564` (0.0/hr*) | `1.156 s` window | `0.03 / 0.03 / 0.03 ms` | `~0.03 ms` | `31,181.8 win/s` | In firmware | `NOT_MEASURED` | — |
| **MAD Statistical Threshold** | Rules | Host CPU | `HOST` | `0.6245 / 0.5583` | `13/24` (54%: misses `0/6` flatline, `1/6` pattern) | `0/564` (0.0/hr*) | `0.726 s` window | — | — | — | Host only | `NOT_MEASURED` | — |
| **Compact GRU Baseline** | FP32 / 115,587 | Host CPU | `HOST` | `0.9360 / 0.8967` | `22/24` (92%: `4/6` flatline) | `1/564` (`37.5/hr*`) | `0.778 s` window | — | — | — | Host only | `NOT_MEASURED` | — |
| **Live External I2C IMU Test** | — | — | `NOT_RUN` | — | — | — | — | — | — | — | — | — | `I2C_SCAN=0`; no IMU attached |

*\*Uncertainty note:* `0/564` false alarms is measured over `96.0 s` of synthetic normal bench replay (`0.0/replay-hour` point estimate, upper 95% Poisson bound `~112/hr` on a 96 s sample). Do **not** extrapolate this to multi-hour field reliability without real sensor recordings.

**Example B Milestone Verdict:**
- **Functional + Physical Silicon Replay (`100%` recall, `0` FA, `104.2 ms < 160 ms` stride, 10-min sustained `0` errors):** `PASS`
- **Live Physical Sensor Validation:** `BLOCKED` (`NOT_RUN` — requires external Qw/ST IMU breakout).

---

### Example C — Trainable Gesture Controller (`gesture_controller`)
- **Splits:** Session-disjoint synthetic 3-axis IMU gestures @ 50 Hz (`32`-sample / `640 ms` windows, `160 ms` stride), personalized single-profile fixture (`NO_GESTURE`, `SHAKE`, `DOUBLE_TAP`, `TILT_LEFT`, `TILT_RIGHT`; `750` test windows + `150` unknown-motion windows; `0` window overlap across splits).
- **Selected seed:** `101` (3 matched seeds `101 / 202 / 303`, `900` steps each, `22.1–23.0 s` CPU train; FP32 test macro-F1 `1.0000 / 0.9987 / 1.0000`).
- **Model hashes:** Base 5-class INT4 `7204522ac2475187` (`56,428 B`, `0` py-vs-C diffs, `0` sat clamps), INT8 `1e255d75d2087e0e` (`104,044 B`, `0` py-vs-C diffs); User-modified 6-class (`+WAVE`) INT4 `b0120c0a58852506` (`56,560 B`, `96,326` params, retrained + exported in `37.70 s`).
- **Silicon vs Host-Ref Parity:** `120/120` replay windows bit-exact (`0` mismatches; `macro-F1 1.0000`, `20/20` unknown rejected, `0/40` false triggers).

| Model / Runtime | Prec / Params | Clock / V | Evidence | Macro-F1 / Acc | Unk Rej / False Triggers | Kernel p50 / p95 / p99 | E2E p50 / p95 / p99 | Throughput | Flash / SRAM / Stack Peak | Power | 10-Min Sustained |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LoomNano FP32 (Seed 101)** | FP32 / 96,261 | Host CPU | `HOST` | `1.0000 / 1.0000` | `150/150` (100%) / `0/300` | — | — | — | — | `NOT_MEASURED` | — |
| **LoomNano INT4 SIMD 2C** | INT4 / 96,261 | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | `1.0000 / 1.0000` (`750/750` host C; `120/120` silicon bit-exact) | `150/150` (100%) / `0/300` (`20/20`, `0/40` silicon) | `122.28 / 122.38 / 122.39 ms` | `122.09 / 122.71 / 122.81 ms` (`+162 us`) | `8.19 win/s` | `296,448 B` (7.07%) / `103,136 B` (19.37%) / `1,204 B` | `NOT_MEASURED` | `600.16 s`, `4,915` win, `0` CRC mm, `0` err, `0` misses (>160 ms) |
| **LoomNano INT4 SIMD 1C** | INT4 / 96,261 | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | Bit-exact `0xe9fb89ab` | Same | `156.56 / 156.65 / 156.66 ms` | — | `6.39 win/s` | Same | `NOT_MEASURED` | — |
| **LoomNano INT4 Scalar 1C** | INT4 / 96,261 | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | Bit-exact `0xe9fb89ab` | Same | `217.26 / 217.37 / 217.38 ms` | — | `4.61 win/s` | Same | `NOT_MEASURED` | — |
| **LoomNano INT8 SIMD 2C** | INT8 / 96,261 | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | `1.0000 / 1.0000` (`HOST` C) | `150/150` / `0/300` | `200.63 / 200.87 / 201.02 ms` | — | `4.99 win/s` | Shared UF2 | `NOT_MEASURED` | — |
| **LoomNano INT4 SIMD 2C (OC)** | INT4 / 96,261 | **250 MHz / 1.15 V OC** *(non-stock)* | `PHYSICAL_MCU_REPLAY` | Bit-exact `0xe9fb89ab` | Same | `73.38 / 73.43 / 73.46 ms` | — | `13.65 win/s` | Same | `NOT_MEASURED` | Restored to 150 MHz after test |
| **LoomNano INT8 SIMD 2C (OC)** | INT8 / 96,261 | **250 MHz / 1.15 V OC** *(non-stock)* | `PHYSICAL_MCU_REPLAY` | Bit-exact | Same | `120.36 / 120.54 / 120.66 ms` | — | `8.31 win/s` | Same | `NOT_MEASURED` | Restored to 150 MHz after test |
| **User Mod (`+WAVE` 6th Class)** | INT4 / 96,326 | Host C (retrained in `37.70 s`) | `HOST` | `1.0000 / 1.0000` (`900/900`) | `150/150` / `0/300` | — | — | — | `56,560 B` `.lnem` | `NOT_MEASURED` | — |
| **Threshold Rules (On-Target C)** | Rules | 150 MHz stock | `PHYSICAL_MCU_REPLAY` | `1.0000 / 1.0000` (base 5 classes) | `150/150` / `0/300` | `0.01 / 0.01 / 0.01 ms` | `~0.01 ms` | `136,239.8 win/s` | In firmware | `NOT_MEASURED` | — |
| **Random Forest (18 Features)** | sklearn | Host CPU | `HOST` | `0.9987 / 0.9987` | `150/150` / `0/300` | — | — | — | Host only | `NOT_MEASURED` | — |
| **Compact 1D-CNN** | FP32 / 75,941 | Host CPU | `HOST` | `1.0000 / 1.0000` | `150/150` / `0/300` | — | — | — | Host only | `NOT_MEASURED` | — |
| **Live External I2C IMU Test** | — | — | `NOT_RUN` | — | — | — | — | — | — | — | `I2C_SCAN=0`; no IMU attached |

**Example C Milestone Verdict:**
- **Functional + Physical Silicon Replay + `+WAVE` User Customization (`1.0000` F1, `122.4 ms < 160 ms` stride, 10-min sustained `0` errors):** `PASS`
- **Live Physical IMU Recognition:** `BLOCKED` (`NOT_RUN` — requires external Qw/ST IMU breakout).

---

## 2. End-to-End Developer Iteration Speed (3 Warm Cycles on Host CPU + Physical RP2350 `COM9`)

Measured on Example B (`96,131` params, full 25-epoch training on Host CPU with 4 threads, incremental Pico SDK Ninja rebuild, software BOOTSEL UF2 flash, and first verified decision over USB serial):

| Stage | Median (s) | Min – Max (s) | Share of Median |
| :--- | :---: | :---: | :---: |
| 1. Data generation & split prep | `0.021` | `0.017 – 0.031` | `0.08%` |
| 2. From-scratch CPU training (25 epochs) | `14.988` | `13.792 – 16.683` | `53.80%` |
| 3. Validation + threshold calibration | `0.118` | `0.090 – 0.149` | `0.42%` |
| 4. INT4 quantize, pack `.lnem`, emit C header | `0.036` | `0.036 – 0.038` | `0.13%` |
| 5. Incremental ARM Cortex-M33 Ninja rebuild | `0.401` | `0.344 – 0.615` | `1.44%` |
| 6. Software BOOTSEL + UF2 transfer/flash | `7.922` | `7.906 – 7.922` | `28.43%` |
| 7. USB CDC re-enum + first verified decision | `0.983` | `0.982 – 0.984` | `3.53%` |
| **Total warm iteration (incl. WSL process overhead)** | **`27.860`** | **`26.949 – 30.829`** | **`100%`** |

Primary bottlenecks: **Host CPU training (`53.8%`)** and **RP2350 USB mass-storage BOOTSEL flash + re-enumeration (`28.4%`)**. Switching to SWD flashing (`openocd`/`picotool` over debug probe) can cut stage 6 from `~7.9 s` to `<1.5 s`.

---

## 3. Linker-Map Memory Ledger (Physical 520 KiB SRAM / 4 MiB Flash)

| Firmware Target | UF2 SHA-256 (first 16) | Flash Payload (% of 4 MiB) | Static SRAM `.data+.bss` (% of 520 KiB) | Free Main SRAM Above `.bss` | Core 0 / Core 1 Stack Regions | Measured Core 0 Stack Peak | Dynamic `malloc` Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `loomnano_rgb_commands.uf2` | `6f50c31cb2df6d1b` | `314,880 B` (`7.51%`) | `100,972 B` (`18.96%`) | `423,316 B` | `4,096 B` / `2,048 B` | `1,284 B` *(via Demo)* | `0` |
| `loomnano_sensor_anomaly.uf2` | `0bcd15ced471507d` | `292,864 B` (`6.98%`) | `101,876 B` (`19.13%`) | `422,412 B` | `4,096 B` / `2,048 B` | `1,276 B` (`31.2%` of 4 KiB) | `0` |
| `loomnano_gesture_controller.uf2` | `b8c14fbc9374ad39` | `296,192 B` (`7.06%`) | `103,136 B` (`19.37%`) | `421,152 B` | `4,096 B` / `2,048 B` | `1,204 B` (`29.4%` of 4 KiB) | `0` |
| `loomnano_starter_demo.uf2` | `0b85664e40d05462` | `328,192 B` (`7.82%`) | `109,088 B` (`20.49%`) | `415,200 B` | `4,096 B` / `2,048 B` | `1,308 B` (`31.9%` of 4 KiB) | `0` |

Every binary compiles with `-Wstack-usage=512` (zero warnings), `heap_allocs=0`, and leaves **>415 KiB** of unused main SRAM headroom.

---

## 4. Release Readiness Decision (`GO / CONDITIONAL-GO / NO-GO`)

- **Staged Free Open-Source Digital Starter Kit Candidate:** **`CONDITIONAL-GO`** *(pending owner release authorization; remains strictly private/local)*
  - **Ready now:** Shared Apache-2.0 runtime, Python CLI, 3 trained ~100K models, 4 verified stock-150 MHz UF2s, 360/360 bit-exact silicon parity, 3× 10-minute sustained zero-error stress runs, clean-room build & public leak gate.
  - **Conditions clearly labeled rather than hidden:**
    1. Examples B & C are validated as `PHYSICAL_MCU_REPLAY` (no physical external IMU attached yet; live-sensor guide and BOM included).
    2. Example A's false activation rate (`3.03%` challenge, `7.33%` synthetic test) exceeds the `<=1%` exploratory goal (`REVISE` noted transparently alongside the `0.0%` FAR grammar baseline).
    3. Binary UF2 distribution ships verbatim third-party notices in [`../release/THIRD_PARTY_NOTICES.txt`](../release/THIRD_PARTY_NOTICES.txt) (Pico SDK BSD-3-Clause, TinyUSB MIT, Newlib, GCC Runtime Library Exception 3.1) and disables experimental overclocking (`SETCLK 250`) by default.
- **Paid/Physical Hardware Kit Launch:** **`NO-GO`** (not authorized in this task; preliminary unit economics worksheet only).
