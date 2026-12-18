# Five-Minute Quickstart — LoomNano Embedded Starter Kit

Get a real ~100K-parameter transformer running offline on your **Pimoroni Tiny 2350** (RP2350) in five minutes with zero cloud services.

---

## Option 1: Try the Prebuilt All-in-One Demo (Fastest, ~2 Minutes)

### 1. Flash the UF2
1. Hold the **BOOT** button on your Pimoroni Tiny 2350, plug it into your computer via USB-C (or press **RESET** while holding **BOOT**), and release.
2. A removable USB drive named `RP2350` will appear.
3. Copy **`embedded/release/loomnano_starter_demo.uf2`** onto the `RP2350` drive.
4. The board reboots automatically at **stock 150 MHz (1.10 V)** and glows soft teal to confirm all embedded INT4 models passed CRC-32 integrity checks.

### 2. Talk to Your Board Offline Over USB Serial
Connect with any serial terminal at **115200 baud** or run our zero-cloud Python CLI:

```sh
python embedded/tools/serial_cli.py --port COM8
```
*(On Linux/macOS, replace `COM8` with `/dev/ttyACM0` or `/dev/tty.usbmodem*`.)*

Try typing plain English commands:
```text
loom> turn the light teal
loom> dim to 20 percent
loom> make it warm white
loom> start breathe mode
loom> set brightness to 150 percent
loom> turn off the light
```
Watch the onboard RGB LED (`GP18/GP19/GP20`) update immediately — and notice that `set brightness to 150 percent` is safely rejected (`UNKNOWN`, `applied: false`) with zero out-of-range PWM values!

### 3. Check Board Identity, Clocks, and Built-in Benchmarks
```text
loom> ID
loom> CLKINFO
loom> I2C_SCAN
loom> RGB_BENCH int4 2 100
loom> ANOM_BENCH int4 2 100
loom> GEST_BENCH int4 2 100
```

---

## Option 2: Train From Scratch, Quantize, Build & Flash (~1–2 Minutes Warm)

### 1. Set Up Python 3.12 Environment (CPU Works Out of the Box)
```sh
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r embedded/requirements.txt
```

### 2. Compile Host C Reference Runtime & Run Unit Tests
```sh
gcc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
  embedded/runtime/loom_embedded.c embedded/tests/test_runtime_c.c \
  -lm -o build/test_runtime_c
./build/test_runtime_c selftest
pytest -v embedded/tests/test_kit_unit.py
```

### 3. Generate Frozen Splits, Train, Quantize (INT4 & INT8), and Verify Host-C Parity
```sh
PYTHONPATH=embedded/tools python -m loom_kit train \
  --example all \
  --embedded-root embedded \
  --c-bin build/test_runtime_c \
  --seeds 101 202 303 \
  --epochs 35
```

### 4. Build RP2350 UF2 Firmware with Pico SDK (CMake + Ninja)
```sh
export PICO_SDK_PATH=/path/to/pico-sdk
cmake -G Ninja -S embedded/firmware -B build/rp2350 -DPICO_BOARD=pimoroni_tiny2350
cmake --build build/rp2350 -j
```
This outputs four flashable UF2 files:
- `loomnano_rgb_commands.uf2` (Example A: INT4 + INT8 + Grammar baseline)
- `loomnano_sensor_anomaly.uf2` (Example B: INT4 + INT8 + EWMA/CUSUM baseline)
- `loomnano_gesture_controller.uf2` (Example C: INT4 + INT8 + Threshold rules baseline)
- `loomnano_starter_demo.uf2` (All three INT4 models + all three classical baselines in one image)

---

## Optional: Stream Live Android / iPhone IMU Data to the RP2350
If you don't have a Qw/ST I2C accelerometer yet, you can stream real 50 Hz 3-axis accelerometer readings from an Android or iPhone (using the free **Sensor Logger** or **phyphox** app) directly into your Tiny 2350 over USB serial:

```sh
# Live gesture classification on real phone motion (drives Tiny 2350 RGB LED):
python embedded/tools/phone_imu_bridge.py --mode live --task gesture --source sensor-logger --port COM9

# Record a real labeled phone session (.npz) for local retraining:
python embedded/tools/phone_imu_bridge.py --mode record --task anomaly --label normal --duration-s 60 --out normal_phone.npz
```
*(Logs are tagged `PHYSICAL_MCU_PHONE_BRIDGE` to distinguish host-bridged phone MEMS data from direct Qw/ST I2C sensors.)*

---

## Recovery & Hardware Safety Notice
- To return to BOOTSEL mode from any Starter Kit firmware without pressing physical buttons, send `BOOTSEL` over serial at 115200 baud, then copy any known-good `.uf2` onto the `RP2350` drive.
- **Stock clocks by default:** Public release UF2s boot strictly at stock **150 MHz (1.10 V)** and disable experimental overclocking (`SETCLK 250`) by default (`-DLOOM_ENABLE_EXPERIMENTAL_OC=0`). Rebuilding with experimental overclocking enabled exceeds RP2350 official specifications, may void hardware warranties, and is strictly at your own risk.
- **Educational use only:** This kit is not designed, verified, or certified for safety-critical, medical, or industrial monitoring applications.
