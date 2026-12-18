<!-- Copyright 2026 Kai Cianflone. SPDX-License-Identifier: Apache-2.0 -->

# LoomNano Embedded Starter Kit — Baseline Comparison, Tradeoffs & Failure Analysis

This report summarizes honest engineering comparisons between ~100K LoomNano INT4/INT8 models and conventional embedded baselines on identical frozen splits and real Pimoroni Tiny 2350 silicon, preserving negative results and failure modes.

---

## 1. Where Simpler Baselines Won vs. Where LoomNano Won

| Example | Best Conventional Baseline | LoomNano INT4 SIMD 2C (150 MHz) | Who Won & Practical Engineering Takeaway |
| :--- | :--- | :--- | :--- |
| **Ex A: RGB Commands** | **Deterministic C Grammar:** `0.16 ms` p50, `0.0%` FAR, `72.41%` challenge / `78.53%` test.<br>**Host TF-IDF LogReg:** `93.10%` challenge / `93.60%` test, `6.06% / 15.33%` FAR. | `49.67 ms` p50 challenge E2E (`60.64 ms` fixed bench), `98.85%` challenge / `81.87%` test, `3.03% / 7.33%` FAR. | **Mixed / Split decision:** LoomNano decisively beats the deterministic grammar on natural paraphrases & typos (`+26.4 pp` on the manual challenge set) and beats TF-IDF on the manual challenge set (`+5.8 pp`, half the FAR). **However**, the grammar is `~430×` faster with `0.0%` false activations, and TF-IDF beats LoomNano on disjoint synthetic test templates (`93.60%` vs `81.87%`). For a rigid CLI, use a grammar; for typo-tolerant natural phrasing, use LoomNano (or a hybrid grammar fast-path + neural fallback). |
| **Ex B: Sensor Anomaly** | **MAD threshold:** `0.6245` AUROC, `13/24` recall.<br>**On-target EWMA+CUSUM:** `0.03 ms`, `0.7306` AUROC, `18/24` recall (`0/6` `pattern_shift`).<br>**Compact GRU (115.6K):** `0.9360` AUROC, `22/24` recall, `1/564` FA. | `104.00 ms` p50 (`<160 ms` stride), `0.9643` AUROC, `24/24` (100%) recall across all 4 anomaly types, `0/564` FA. | **LoomNano won on quality across every baseline.** Classical amplitude/residual methods fundamentally cannot catch in-envelope temporal anomalies (`pattern_shift`, `0/6` for EWMA+CUSUM) or quiet dropouts (`flatline`, `0/6` for MAD). LoomNano catches `6/6` of every anomaly class within the `160 ms` real-time stride budget, beating even a larger 115.6K GRU (`0.9643` vs `0.9360`). |
| **Ex C: Gesture Controller** | **On-target Threshold Rules:** `0.01 ms`, `1.0000` macro-F1 on base 5 synthetic classes.<br>**Random Forest (18 feat):** `0.9987` macro-F1.<br>**Compact 1D-CNN (75.9K):** `1.0000` macro-F1. | `122.28 ms` p50 (`<160 ms` stride), `1.0000` macro-F1, `150/150` unknown rej; **`+WAVE` 6th class retrained in `37.70 s` -> `1.0000` macro-F1.** | **Rules tied on the fixed 5 synthetic classes at `10,000×` lower latency.** On clean, well-separated synthetic gestures, hand-crafted thresholds are unbeatable on compute. LoomNano's real maker value is **zero-code customization**: recording and adding a 6th gesture (`+WAVE`) required zero new C feature logic and reached `1.0000` macro-F1 in `37.7 s` on CPU. Live-sensor separation on noisy human wrist motion remains `NOT_RUN` until an IMU is wired. |

---

## 2. Precision, Kernel & Clock Tradeoffs on RP2350 Silicon

Across all three examples at stock **150 MHz**:
1. **INT4 vs INT8:** Packed INT4 is **1.64×–1.78× faster** than INT8 (`60.6 vs 107.7 ms` RGB; `104.0 vs 181.3 ms` Anomaly; `122.3 vs 200.6 ms` Gesture) and **42%–46% smaller** in flash (`56–66 KB` vs `104–113 KB`) with virtually zero accuracy degradation (`0.9643` vs `0.9665` AUROC on Anomaly; `98.85%` vs `98.85%` on RGB challenge; `1.0000` vs `1.0000` on Gesture). INT4 is faster on RP2350 because XIP flash read bandwidth (`50 MHz` QSPI) is halved per matrix-vector multiply.
2. **Scalar 1C → SIMD 1C → SIMD 2C:** Cortex-M33 `SMLAD` 2×16-bit MAC (`SIMD 1C`) delivers **1.39×–1.45×** speedup over portable scalar C11; splitting output rows across Core 0 + Core 1 via the lightweight WFE/SEV mailbox (`SIMD 2C`) adds another **1.28×–1.33×**, giving **1.78×–1.91×** total speedup with **bit-identical CRC-32 outputs** (`0x2962cc73`, `0xe44a538b`, `0xe9fb89ab`).
3. **Stock 150 MHz vs. Owner-Validated 250 MHz / 1.15 V OC:** Running at 250 MHz (`QMI CLKDIV=3` → `83.3 MHz` QSPI) scales throughput linearly by **1.667×** (`25.21`, `16.03`, `13.65 dec/s` for Ex A/B/C) with identical CRC-32 and die temp rising only `~1.0–1.5 °C` (`~40.7 °C` max). Stock 150 MHz already meets every latency target (`<250 ms` for Ex A, `<160 ms` stride for Ex B & C), so stock clock is the default.

---

## 3. Concrete Failure Cases & Root-Cause Findings

Preserving real failure modes observed during host and hardware evaluation:

1. **Example A — `"turn the light teal"` false abstention (the 1/87 manual challenge miss):**
   - On the selected seed-202 INT4 model, `"turn the light teal"` predicted `SET_COLOR` (`color=teal`) as top-1 with `SET_COLOR - UNKNOWN = +16.66` (highly confident it is NOT unknown), yet was abstained as `UNKNOWN` because the runtime checked `top1 - top2 < margin` where `top2` was `POWER_ON` (margin `1.96 < 2.60`).
   - *Lesson:* Comparing `top1` against `top2` penalizes commands with a plausible secondary intent (`SET_COLOR` implies `POWER_ON`). Checking `top1 - logit[UNKNOWN]` separately from inter-intent ambiguity is a cleaner abstention policy for the next iteration.
2. **Example A — False activation rate (`3.03%` challenge / `7.33%` disjoint synthetic test vs. `<=1%` exploratory target):**
   - Out-of-domain phrases containing color/brightness-adjacent substrings (e.g., `"what is the weather"` or adversarial out-of-range inputs like `"brightness 500%"` before firmware range rejection) occasionally crossed the margin threshold on unseen phrasing. Note that **0 out-of-range hardware commands** ever reached the LED because firmware independently validates all decoded command IDs and bounds (`0..100%`, valid color/mode enums).
   - *Lesson:* Character-level ~100K models generalize well on character typos (`"bightness 40"`, `"warrm white"`) but need either a higher margin / `UNKNOWN`-specific logit gate or a lightweight deterministic pre-filter for numeric bounds to hit `<=1%` FAR across arbitrary unseen text.
3. **Example B — Bounded saturation clamps (`max_sat_clamps = 4` per anomalous spike window):**
   - Extreme spike anomalies intentionally drive normalized inputs above `±8.0`, triggering `4` explicit Q12 saturating clamps inside the fixed-point runtime (`sat_clamps=2,886` across `5,772` stress windows, `0` errors, `0` CRC mismatches). Crucially, this is **safe, bounded saturation** (never undefined signed overflow), and all 18 INT4/INT8 linear layers sit well within 32-bit accumulator headroom (`<=21 bits` worst-case).
4. **Example B & C — Synthetic replay ceiling vs. real IMU noise:**
   - Example C's `1.0000` macro-F1 and Example B's `0/564` normal false alarms over `96 s` reflect clean synthetic 3-axis bench waveforms. Real MEMS accelerometers add hand-orientation drift, gravity coupling, sensor bias temperature drift, and unmodeled daily motions; real-world macro-F1 will be lower and false-alarm estimates require multi-hour live recordings.
5. **Firmware bring-up bug caught & fixed during development (GCC `-O3` stack-paint inline):**
   - Enabling `-O3` inlined `board_stack_paint()` into `main()`, causing the stack watermark painter to overwrite `main()`'s active stack frame before USB init. Disassembly (`arm-none-eabi-objdump`) caught it immediately; marking the watermark helpers `__attribute__((noinline))` and painting strictly `lim .. sp - 128` fixed it cleanly, verified with `-Wstack-usage=512` (0 warnings) and measured Core 0 stack peaks of `1,204–1,308 B` (`<32%` of the 4 KiB stack).

---

## 4. Memory & Developer Iteration Breakdown

- **Flash efficiency:** Even the **All-in-One Starter Demo** holding all three INT4 models plus the Pico SDK USB stack uses only **`328.4 KB` (`7.83%`)** of the Tiny 2350's `4 MiB` flash.
- **SRAM efficiency:** All working buffers (`LoomWorkspace = 67,052 B`), static state, and USB CDC buffers fit in **`101.0–109.1 KB` (`18.96%–20.49%`)** of the `520 KiB` SRAM, leaving **`>415 KiB`** free with **`0` heap allocations**. (By contrast, a ~1M INT4 model's `~530 KB` weights exceed total SRAM and must stream from XIP flash.)
- **Iteration bottleneck:** In the `27.86 s` warm developer loop (`train 14.99 s` + `flash 7.92 s` + `build 0.40 s` + `first decision 0.98 s`), CPU training and USB mass-storage flashing account for `82%` of wall time.

---

## 5. Recommended Next Experiment

1. **Wire a single Qw/ST 6-axis IMU breakout (LSM6DSO or LIS3DH, ~\$5–\$10) to the Tiny 2350 Qw/ST port** and collect 30+ minutes of live normal bench vibrations (Example B) plus 3+ independent user gesture sessions (Example C) using [`tools/capture_gestures.py`](../tools/capture_gestures.py) to upgrade Examples B & C from `PHYSICAL_MCU_REPLAY` to `PHYSICAL_MCU_LIVE`.
2. **Example A abstention upgrade:** Separate `logit[top1] - logit[UNKNOWN]` from `top1 - top2` inter-class margin and add a deterministic out-of-range numeric guard (`>100%` / `<0%`) ahead of the neural classifier, then re-evaluate on the frozen challenge and disjoint test splits to push FAR below `1%` without sacrificing `"turn the light teal"`.
3. **Optional SWD probe flashing:** Connect a Raspberry Pi Debug Probe to cut the `7.9 s` UF2 flash step to `<1.5 s`, bringing warm end-to-end iteration under `20 s`.
