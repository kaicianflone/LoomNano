<!-- Copyright 2026 Kai Cianflone. SPDX-License-Identifier: Apache-2.0 -->

# Release Readiness & Public/Private Boundary Summary

This document separates what is **public-ready** in the staged LoomNano Embedded Starter Kit candidate, what requires **cleanup or an owner release decision**, and what remains **strictly private** outside this candidate.

> **Current status:** Staged **locally only** on a local feature branch. Nothing has been pushed, uploaded, or published.

---

## 1. Public-Ready Components (Apache-2.0 Clean-Room Verified)

These components are original, self-contained, have zero dependencies on private repositories or proprietary services, and pass our private release-gate audit (Public Leak Gate, SPDX header check, `.lnem` CRC-32 check, `.uf2` binary scan, host C11 ASan/UBSan self-test, and pytest):

- **Shared Embedded C Runtime:** `embedded/runtime/loom_embedded.h`, `embedded/runtime/loom_embedded.c` (Q12 fixed-point transformer runtime, `LNEM v1`, INT4/INT8, `SCALAR_1C` / `SIMD_1C` / `SIMD_2C`, zero `malloc`, `-Wstack-usage=512` clean).
- **Optional Verification Boundary Header:** `embedded/runtime/loom_verify_adapter.h` (pure C99 read-only metadata struct + contract inspection helper; zero proprietary dependencies).
- **Python Training, Evaluation & Export CLI:** `embedded/tools/loom_kit/*`, `serial_cli.py`, `phone_imu_bridge.py`, `capture_gestures.py`, `hardware_bench.py`, `measure_iteration_speed.py`, `generate_charts.py`, `embedded/requirements.txt`.
- **Three Reference Projects (Datasets, Scripts, Trained INT4/INT8 Models & C Headers):**
  - `embedded/examples/rgb_commands/` (`100,962` params, `rgb_int4.lnem`, `rgb_int8.lnem`)
  - `embedded/examples/sensor_anomaly/` (`96,131` params, `anomaly_int4.lnem`, `anomaly_int8.lnem`)
  - `embedded/examples/gesture_controller/` (`96,261` params, `gesture_int4.lnem`, `gesture_int8.lnem`, `gesture_6cls_wave_int4.lnem`)
- **RP2350 Firmware Sources & CMake Build:** `embedded/firmware/CMakeLists.txt`, `board_tiny2350.h`, `classical_baselines.h`, `sensor_source.h`, `starter_kit_main.c` (clean-room rebuildable against public Raspberry Pi Pico SDK `2.3.1`).
- **Host Unit Tests & Documentation:** `embedded/tests/`, `embedded/README.md`, `embedded/QUICKSTART.md`, `embedded/docs/`, `embedded/benchmarks/` (raw JSON receipts, charts, `SCORECARD.md`, `COMPARISON_REPORT.md`).

---

## 2. Items Requiring Owner Decision or Optional Follow-Up Before Public Release

| Item | Current State | Decision / Action Needed |
| :--- | :--- | :--- |
| **Prebuilt `.uf2` binaries in Git vs. GitHub Releases** | 4 stock-150 MHz UF2s (`~2.46 MB` total, experimental OC disabled by default) + `SHA256SUMS.txt` + verbatim `THIRD_PARTY_NOTICES.txt` are staged in `embedded/release/`. | Decide whether to ship `.uf2` files as GitHub Release assets (recommended to keep Git history slim) alongside `THIRD_PARTY_NOTICES.txt` and `SHA256SUMS.txt`. |
| **Example A FAR (`3.03%` challenge / `7.33%` synth test)** | Exceeds exploratory `<=1%` FAR target (`REVISE`), though `0` invalid hardware commands ever reach the LED and challenge exact match is `98.85%`. | Acceptable as a transparent educational example showing neural-vs-grammar tradeoffs, OR tune the abstention policy (`logit[top1] - logit[UNKNOWN]`) before v1.0 tag. |
| **Live External I2C IMU Evidence (Examples B & C)** | Validated on real RP2350 silicon as `PHYSICAL_MCU_REPLAY`; live sensor labeled `NOT_RUN` (`I2C_SCAN=0`). | Acceptable for digital starter kit release with current explicit `PHYSICAL_MCU_REPLAY` labels, OR wire a Qw/ST IMU breakout to capture live bench demos prior to launch. |
| **Optional Physical Bundle BOM / Pricing** | Moved strictly outside the public candidate to private business docs; no inventory purchased or storefront opened. | Keep separate from the free open-source digital release; evaluate only after organic developer demand is validated. |
| **Pico 2 (`pico2`) Compatibility Claim** | Only **Pimoroni Tiny 2350 Headered** was physically flashed and tested. | Do not advertise Pico 2 support until a physical Pico 2 board is built, flashed, and bench-verified (LED/I2C pin mappings differ). |

---

## 3. Strictly Private Components Excluded from Public Candidate

The following remain completely outside the public staging tree and are verified absent during private release-gate checks:

- **Commercial verification internals:** Commercial verification engines, automated guard generators, commercial SDK code, and internal verification receipts.
- **Private research:** Unreleased checkpoints, experimental branches, internal training infrastructure, and private repositories.
- **Internal project management & personal metadata:** Issue tracker IDs, local machine usernames/absolute paths, personal email addresses, and full-flash private board backups.
- **Historical 2-model audit firmware binary:** Remains in the owner's private workbench for board recovery; the public starter kit builds entirely from open Apache-2.0 sources + public Pico SDK.
