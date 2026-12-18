# Wiring, Hardware Pinout & Board Compatibility

## Verified Physical Target

All hardware benchmarks in this kit were collected on:
- **Board:** Pimoroni Tiny 2350 Headered (PIM766)
- **MCU:** Raspberry Pi RP2350A (dual ARM Cortex-M33 @ stock 150 MHz, 1.10 V; 520 KiB on-chip SRAM)
- **Flash:** Winbond W25Q32JV 4 MiB QSPI flash (`JEDEC 0xef4016`, `QMI CLKDIV=3` -> 50 MHz stock QSPI SCK)
- **Interface:** USB-C (power + 115200 baud USB CDC serial)

> **Important compatibility note:** This kit is built against Pico SDK `PICO_BOARD=pimoroni_tiny2350`. Standard **Raspberry Pi Pico 2** boards use the same RP2350A silicon (so the core runtime compiles cleanly with `-DPICO_BOARD=pico2`), **but** Pico 2 does not have the Tiny 2350's three-channel active-low RGB LED on GP18/GP19/GP20 (Pico 2 has a single active-high green LED on GP25 and no Qw/ST JST-SH socket). Do not assume pin-for-pin compatibility without adjusting pin macros in `embedded/firmware/board_tiny2350.h` and testing on a physical Pico 2.

---

## Verified Pimoroni Tiny 2350 Pin Map

| Function | RP2350 GPIO | Notes |
| --- | --- | --- |
| Onboard Red LED | `GP18` | Active-low (common anode), 4.7 kHz hardware PWM (`255 - duty`) |
| Onboard Green LED | `GP19` | Active-low (common anode), 4.7 kHz hardware PWM (`255 - duty`) |
| Onboard Blue LED | `GP20` | Active-low (common anode), 4.7 kHz hardware PWM (`255 - duty`) |
| User Button | `GP23` | Active-low onboard switch |
| Qw/ST I2C0 SDA | `GP12` | 3.3 V logic, 400 kHz I2C0 on JST-SH Qw/ST connector |
| Qw/ST I2C0 SCL | `GP13` | 3.3 V logic, 400 kHz I2C0 on JST-SH Qw/ST connector |
| Internal Die Temp | `ADC4` | Uncalibrated nominal formula; relative drift only |

---

## Wiring Guides by Example

### Example A — Offline RGB Commands (Zero Extra Hardware Required)
- Connect the Pimoroni Tiny 2350 directly to your computer with a **USB-C data cable**.
- No breadboard or external LEDs required — firmware drives the onboard RGB LED on `GP18/GP19/GP20`.

### Examples B & C — Sensor Anomaly & Gesture Controller
1. **No external sensor attached (USB Replay Mode — Verified on Silicon):**
   - Connect Tiny 2350 over USB-C only.
   - Run `ANOM_REPLAY` / `GEST_REPLAY` over USB serial. The RP2350 executes the exact same quantized transformer inference and drives the onboard RGB LED (green/amber/red for anomalies; class-coded colors for gestures).
2. **Android / iPhone MEMS Bridge (`PHYSICAL_MCU_PHONE_BRIDGE` — Zero Extra Hardware):**
   - Stream live 50 Hz 3-axis accelerometer data from an Android or iPhone into the RP2350 over USB serial using `embedded/tools/phone_imu_bridge.py` (`--source sensor-logger`, `--source phyphox`, or `--source udp`).
   - On Android over USB, you can tunnel locally without Wi-Fi via `adb reverse tcp:8765 tcp:8765` and point Sensor Logger to `http://127.0.0.1:8765/data`.
   - Use `--mode record` to capture real labeled `.npz` sessions for local retraining. Because data arrives over USB serial rather than the Tiny 2350's I2C pins, results are explicitly labeled `PHYSICAL_MCU_PHONE_BRIDGE` (not direct I2C `PHYSICAL_MCU_LIVE`).
3. **Optional Live 3/6-Axis IMU over Qw/ST I2C (Documented Adapter — Live IMU Test Pending Physical Sensor):**
   - Plug a 4-pin JST-SH Qw/ST cable between the Tiny 2350 Qw/ST port (`GP12=SDA`, `GP13=SCL`, `3V3`, `GND`) and a supported 3.3 V IMU breakout:
     - **MPU6050 / MPU6500** (`0x68` or `0x69`, `WHO_AM_I` = `0x68`/`0x70`/`0x71`)
     - **LIS3DH** (`0x18` or `0x19`, `WHO_AM_I` = `0x33`)
     - **LSM6DS3 / LSM6DSO** (`0x6A` or `0x6B`, `WHO_AM_I` = `0x69`/`0x6A`/`0x6C`)
   - Send `I2C_SCAN` over serial to verify address detection and driver binding before running `CAPTURE_IMU 32`.

---

## Recovery & Safe Reflashing

- Every Starter Kit UF2 supports software bootloader entry: send `BOOTSEL` over serial (115200 baud) or hold the physical `BOOT` button while pressing `RESET`.
- Copy any `.uf2` file onto the mounted `RP2350` USB drive.
- All shipped UF2 images boot strictly at **stock 150 MHz (1.10 V)**, disable experimental overclocking (`SETCLK 250`) by default (`-DLOOM_ENABLE_EXPERIMENTAL_OC=0`), and never persist overclock settings across resets. Rebuilding with experimental overclocking enabled exceeds RP2350 official specifications, may void hardware warranties, and is strictly at your own risk.
