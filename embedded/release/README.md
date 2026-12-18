<!-- Copyright 2026 Kai Cianflone. SPDX-License-Identifier: Apache-2.0 -->

# Staged RP2350 Firmware Releases & Recovery Guide

**Verified physical target:** **Pimoroni Tiny 2350 Headered** (`RP2350A`, 520 KiB SRAM, 4 MiB W25Q32JV QSPI flash, stock **150 MHz** `sys_clk`, `QMI CLKDIV=3` / 50 MHz QSPI).

> **Board compatibility notice:** Only the Pimoroni Tiny 2350 Headered has been flashed and verified on hardware. Do **not** assume pin-compatible operation on Raspberry Pi Pico 2 without adapting the active-low RGB LED pins (`GP18/19/20`) and Qw/ST I2C0 pins (`GP12/13`) and re-testing on silicon.

---

## Release UF2 Artifacts (Stock 150 MHz)

Verify hashes before flashing:

```bash
sha256sum -c embedded/release/SHA256SUMS.txt
```

| File | Build ID | Contents | Flash Payload | Static SRAM |
| :--- | :--- | :--- | :---: | :---: |
| `loomnano_starter_demo.uf2` | `LOOM_KIT_DEMO_ALL_V1` | **All-in-One Demo:** RGB + Anomaly + Gesture INT4 models + all baselines | `328,448 B` (7.83%) | `109,088 B` (20.49%) |
| `loomnano_rgb_commands.uf2` | `LOOM_KIT_RGB_V1` | Example A (RGB INT4 + INT8 + C grammar baseline) | `314,880 B` (7.51%) | `100,972 B` (18.96%) |
| `loomnano_sensor_anomaly.uf2` | `LOOM_KIT_ANOMALY_V1` | Example B (Anomaly INT4 + INT8 + EWMA/CUSUM baseline) | `292,864 B` (6.98%) | `101,876 B` (19.13%) |
| `loomnano_gesture_controller.uf2` | `LOOM_KIT_GESTURE_V1` | Example C (Gesture INT4 + INT8 + threshold rules baseline) | `296,448 B` (7.07%) | `103,136 B` (19.37%) |

Exact section sizes and linker symbol addresses for all four images are recorded in [`../benchmarks/memory_linker_ledger.json`](../benchmarks/memory_linker_ledger.json) (raw `.elf.map` linker maps are excluded from public releases to avoid leaking local toolchain paths).

---

## Flashing Instructions

1. Hold **BOOT** on the Tiny 2350, press and release **RESET** (or plug in USB-C while holding **BOOT**), then release **BOOT**.
2. Wait for the `RP2350` USB mass-storage drive to mount.
3. Copy your chosen `.uf2` file onto the `RP2350` drive. The board reboots automatically into the USB serial console (`115200` baud; baud rate is ignored on native USB CDC).
4. Once any starter kit firmware is running, you can enter BOOTSEL purely in software by sending `BOOTSEL` over USB serial—no buttons needed.

---

## Recovery Instructions (Restoring a Known-Good Image)

RP2350's ROM bootloader is immutable in mask ROM and cannot be bricked by flashing a `.uf2`.

1. **Software hang or unresponsive USB serial:** Hold **BOOT**, press **RESET** (or unplug/replug USB-C while holding **BOOT**). The `RP2350` drive will reappear immediately.
2. **Return to stock clock/voltage:** All starter kit UF2s boot strictly at stock **150 MHz (1.10 V)** and disable experimental overclocking (`SETCLK 250`) by default (`-DLOOM_ENABLE_EXPERIMENTAL_OC=0`). If you explicitly rebuild with `-DLOOM_ENABLE_EXPERIMENTAL_OC=1`, non-stock clocks exceed official RP2350 specifications, may void warranties, are used strictly at your own risk, and clear completely on reset or `SETCLK 150`.
3. **Restore a previous image:** Copy your archived known-good `.uf2` (for example, `loomnano_starter_demo.uf2` or your prior RP2350 benchmark UF2) to the `RP2350` drive. If you previously captured a raw 4 MiB flash backup with `picotool`, restore it in BOOTSEL mode with `picotool load -t bin -o 0x10000000 flash_backup.bin -f`.

---

## Binary License Notice

Compiled `.uf2` files statically link the **Raspberry Pi Pico SDK** (BSD-3-Clause), **TinyUSB** (MIT), **Newlib** (mixed BSD/permissive), and **GCC runtime libraries** (GPL-3.0 with GCC Runtime Library Exception 3.1) in addition to Apache-2.0 LoomNano code. Verbatim third-party copyright notices and license texts are bundled in [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt) and must accompany any redistributed `.uf2` binary. See [`../docs/PROVENANCE_AND_LICENSES.md`](../docs/PROVENANCE_AND_LICENSES.md) for full provenance and trademark notices.
