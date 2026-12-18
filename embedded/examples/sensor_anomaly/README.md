# Example B — Learn Normal Sensor Behavior (Local Anomaly Detection)

Teach a ~91K-parameter causal LoomNano transformer what normal 3-axis vibration/orientation patterns look like, then flag unfamiliar behavior locally on the RP2350.

## Evidence Scope & Sensor Provenance
- **Current Hardware Evidence (`PHYSICAL_MCU_REPLAY`):** No external I2C accelerometer was connected to the Tiny 2350 Qw/ST port during bench validation (`I2C_SCAN` returned `0` devices). Full quantized inference, threshold alerting, fault injection (`ERR_INFER -10`), and onboard RGB status LEDs (green = normal, amber = near threshold, red = anomaly) were executed on **physical RP2350 silicon** via USB sensor-stream replay.
- **Dataset Provenance (`SYNTHETIC_TABLETOP_BENCHMARK`):** Deterministic seeded synthetic 50 Hz 3-axis tabletop vibration + slow tilt sessions (`W=32` samples = `0.64 s`, stride `8` = `0.16 s`), split strictly by independent sessions across `train` / `val` / `test`. Normalization (`mean`, `std`) and anomaly threshold are fit strictly on train/val splits.
- **Live Sensor Adapter:** `embedded/firmware/sensor_source.h` supports plug-and-play Qw/ST I2C (`GP12=SDA, GP13=SCL`) detection for `MPU6050`, `LIS3DH`, and `LSM6DS3/LSM6DSO` once connected.

## Anomaly Categories Tested
1. **Impulse spikes** (sharp mechanical shocks)
2. **Gradual drift** (monotonic offset ramp)
3. **Flatline / dropout** (frozen sensor output)
4. **Unexpected temporal pattern** (high-frequency harmonic instability inside normal amplitude bounds — specifically designed to challenge amplitude-only thresholds)

## Responsible Limitations & Safety Disclaimer
- **Educational bench demonstration only:** Not designed, tested, verified, or certified for safety-critical, medical, industrial fault-protection, automotive, or life-safety monitoring or alarms.
- False-alarm-per-hour estimates are extrapolated from short bench replay durations and explicitly carry duration uncertainty.
- Always report MCU per-window compute latency separately from total detection delay (which includes the `0.64 s` window acquisition time).
