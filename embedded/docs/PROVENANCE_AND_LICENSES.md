# Provenance, Licensing & Public/Private Boundary Manifest

## 1. Public-Ready Original Components (Apache-2.0, Copyright 2026 Kai Cianflone)

Copyright 2026 Kai Cianflone, to the extent of rights held. Original software, documentation, and reference models in this directory are distributed under the repository's [Apache License 2.0](../../LICENSE). The source was prepared with AI assistance.

All files staged in the clean public candidate under `embedded/` are newly authored, clean-room Apache-2.0 works derived strictly from the public `LoomNano` architecture (`kaicianflone/LoomNano`, `06a03a5`, Apache-2.0):

| Component | Path | License | Provenance |
| --- | --- | --- | --- |
| Shared Native C Runtime | `embedded/runtime/loom_embedded.h`, `loom_embedded.c` | Apache-2.0 | Clean-room dual-core RP2350 + portable C11 INT4/INT8 transformer runtime |
| Optional LoomVerify Adapter Header | `embedded/runtime/loom_verify_adapter.h` | Apache-2.0 | Public read-only contract interface only (zero proprietary dependencies) |
| RP2350 Board & Sensor Adapters | `embedded/firmware/board_tiny2350.h`, `sensor_source.h`, `classical_baselines.h`, `starter_kit_main.c`, `CMakeLists.txt` | Apache-2.0 | Built against official Pico SDK `pimoroni_tiny2350` header |
| Python Training / Quant / Export CLI | `embedded/tools/loom_kit/*.py`, `serial_cli.py`, `phone_imu_bridge.py`, `hardware_bench.py`, `capture_gestures.py` | Apache-2.0 | Deterministic seeded generators, PyTorch trainer, LNEM v1 packer, host-C parity runner |
| Trained Reference Models (INT4 & INT8) | `embedded/examples/*/models/*.lnem`, `*.safetensors` | Apache-2.0 | Trained from scratch on deterministic seeded synthetic corpora (zero external copyrighted data) |
| Evaluation & Synthetic Datasets | `embedded/examples/*/data/*` | Apache-2.0 | Deterministic seeded synthetic bench fixtures (explicitly labeled synthetic) |
| Host Unit & Differential Tests | `embedded/tests/test_runtime_c.c`, `test_kit_unit.py` | Apache-2.0 | ASan/UBSan + pytest suite |
| Documentation & Benchmarks | `embedded/README.md`, `QUICKSTART.md`, `docs/*`, `benchmarks/*` | Apache-2.0 | Generated directly from measured raw logs and hashes |

---

## 2. Third-Party Build & Runtime Dependencies (Not Redistributed in Source)

| Dependency | License | Role |
| --- | --- | --- |
| Raspberry Pi Pico SDK (2.3.1) | BSD-3-Clause | RP2350 hardware headers & startup/USB CDC library (statically linked into compiled UF2s) |
| TinyUSB (via Pico SDK) | MIT | USB CDC serial device stack (statically linked into compiled UF2s) |
| Newlib (4.5.0) | Mixed BSD / Permissive | Embedded C standard library (statically linked into compiled UF2s) |
| ARM GNU Toolchain (`arm-none-eabi-gcc` 15.2.1) | GPL-3.0 + GCC Runtime Library Exception 3.1 | Cross-compiler and `libgcc` runtime for Cortex-M33 |
| PyTorch (`torch==2.6.0`) | BSD-3-Clause | Host training framework |
| NumPy, SciPy, scikit-learn, Matplotlib | BSD-3-Clause / PSF | Host data processing, classical baselines, and plotting |
| SafeTensors, pyserial, pytest | Apache-2.0 / BSD-3-Clause / MIT | Checkpoint I/O, USB serial, unit tests |

> **Compiled UF2 binary notice:** Compiled `.uf2` images statically link Raspberry Pi Pico SDK (BSD-3-Clause), TinyUSB (MIT), Newlib, and GCC runtime libraries (under GCC Runtime Library Exception 3.1). Verbatim third-party license texts and copyright notices are bundled in [`../release/THIRD_PARTY_NOTICES.txt`](../release/THIRD_PARTY_NOTICES.txt) and must accompany any redistributed `.uf2` binary.

---

## 3. Trademarks, Safety & Hardware Disclaimers

- **Trademarks / No Endorsement:** Raspberry Pi, RP2350, and Pico are trademarks of Raspberry Pi Ltd. Pimoroni, Tiny 2350, and Qw/ST are trademarks of Pimoroni Ltd. Arm and Cortex are registered trademarks of Arm Limited. Llama is a trademark of Meta Platforms, Inc. PyTorch is a trademark of the Linux Foundation. Sensor Logger and phyphox belong to their respective developers. All third-party names and trademarks are used strictly for factual compatibility and comparison identification and imply no affiliation or endorsement.
- **Educational Use Only (Non-Safety-Critical):** This starter kit is an educational developer tool and bench demonstration. It is not designed, verified, or certified for safety-critical, medical, industrial fault-protection, automotive, or life-safety monitoring.
- **Stock Clocks & Overclocking Risk:** Public release `.uf2` binaries boot strictly at stock **150 MHz (1.10 V)** and disable experimental overclocking (`SETCLK 250`) by default (`-DLOOM_ENABLE_EXPERIMENTAL_OC=0`). Enabling non-stock clock/voltage profiles exceeds RP2350 official specifications, may void hardware warranties, and is strictly at the user's own risk.

---

## 4. Strictly Excluded Private Components (Never Staged in Public Candidate)

Verified absent during private release-gate staging (0 leaks):
- Unreleased research checkpoints, experimental branches, and private repository history
- Commercial verification tools, formal certificate packs, and internal business/pricing materials
- Device flash backup dumps, local build paths, and personal credentials/emails
