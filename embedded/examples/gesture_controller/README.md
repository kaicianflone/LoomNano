# Example C — Trainable Gesture Controller

Record custom movements, train a ~91K-parameter time-series LoomNano transformer from scratch, quantize to packed INT4/INT8, and run gesture-to-action inference locally on the RP2350.

## Classes & Fixed Signal Pipeline
- **Sample Rate & Window:** `50 Hz`, 3-axis accelerometer `(ax, ay, az)`, `W=32` samples (`0.64 s`), stride `8` (`0.16 s`).
- **Base Classes (5):** `NO_GESTURE`, `SHAKE`, `DOUBLE_TAP`, `TILT_LEFT`, `TILT_RIGHT` (plus an independent `UNKNOWN_MOTION` distractor set covering single taps, pitch forward, walking jitter, and inverted holds).
- **Bounded Actions:** Maps each detected gesture to distinct onboard RGB LED effects and serial events (`GEST_OUT`).
- **Scope (`PHYSICAL_MCU_REPLAY`, personalized bench sessions):** Evaluated on independent held-out sessions with zero overlapping windows across split boundaries. Live IMU gesture capture requires connecting a supported 3.3 V Qw/ST IMU (`MPU6050`, `LIS3DH`, `LSM6DS3/LSM6DSO`) to `GP12/GP13`.

## Learn-by-Doing Modification Tutorial: Adding a 6th Custom Gesture (`WAVE`)
1. Record or generate labeled examples for your new class:
   ```sh
   python embedded/tools/capture_gestures.py --port COM8 --label WAVE --windows 20 --out my_wave.csv
   ```
   *(Or reproduce our deterministic 6-class experiment automatically via `loom_kit train --example gesture`.)*
2. Retrain from scratch with `include_wave=True`, pack to `gesture_6cls_wave_int4.lnem`, verify Host-C bit-exact parity, rebuild, and flash!
3. See `eval_report.json` (`user_modification_add_wave_class`) and `embedded/benchmarks/SCORECARD.md` for the exact measured accuracy, macro-F1, blob size, and end-to-end retrain+export time of adding the `WAVE` class.
