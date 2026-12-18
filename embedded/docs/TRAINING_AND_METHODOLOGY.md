# Training Basics, Architecture, Memory Model & Benchmark Methodology

## 1. Shared LoomNano Embedded Architecture (`LNEM v1`)

All three reference applications share a single fixed-point C11 runtime (`embedded/runtime/loom_embedded.c`) derived directly from the public LoomNano transformer primitives:
- **Backbone:** `d_model = 64`, `n_heads = 4` (`head_dim = 16`), `d_ff = 80`, `n_layers = 3`, RoPE (`theta = 100.0`), RMSNorm, SwiGLU FFN, no-bias linear projections.
- **Parameter counts:** ~91K–98K trainable parameters depending on input/output heads (discrete token embedding for Example A; 3-channel normalized linear stem for Examples B and C).
- **Precision:** Switchable per-row symmetric **packed INT4** (`[-8..+7]`, 2 nibbles/byte) or **INT8** (`[-127..+127]`, 1 byte/weight) with dynamic symmetric INT8 activations (`[-127..+127]`) and `int64_t`-safe dequantization scaling (`int32_t` MAC accumulators have >400× overflow headroom for `cols <= 80`).
- **Switchable RP2350 kernels:** `SCALAR_1C` (portable reference), `SIMD_1C` (Cortex-M33 `SMLAD` 2×16-bit MAC + 256-entry nibble-pair LUT in SRAM), and `SIMD_2C` (Core 0 + Core 1 WFE/SEV row split). All three produce **bit-exact identical `int32_t` activations and logits**.
- **Safety & Integrity:** Every `LNEM v1` model carries a 64-byte header with magic, format version, dimensions, calibrated threshold, and IEEE CRC-32 payload checksum validated on boot. Firmware performs zero dynamic heap allocations (`malloc` = 0) and validates all command IDs, argument ranges, and sensor input bounds independently.

---

## 2. Memory Model (RP2350: 520 KiB SRAM, 4 MiB QSPI Flash)

- **Flash-resident weights:** Quantized `LNEM` blobs live in flash (`const uint8_t __attribute__((aligned(4)))` in `.rodata`) and are read directly over XIP without copying into SRAM.
  - Typical 100K INT4 `LNEM` blob: **~55–65 KiB** (includes per-row Q14 scales, embeddings/stem, norms, and heads — not just raw nibbles).
  - Typical 100K INT8 `LNEM` blob: **~100–110 KiB**.
  - All three INT4 models combined in `loomnano_starter_demo.uf2`: **~180 KiB** of 4 MiB flash (<5%).
- **Static SRAM workspace:** A single statically allocated `LoomWorkspace` (`LOOM_MAX_D_MODEL=64`, `LOOM_MAX_D_FF=80`, `LOOM_MAX_CTX=48`) occupies **~66 KiB** in `.bss` and is reused across models.
- **Measured stack watermarks:** Core 0 stack is painted with `0xA5A5A5A5` at boot and read back after benchmarks and 10-minute stress runs.

---

## 3. Benchmark Methodology & Evidence Categories

Every claim in this repository is tagged with one of four explicit evidence categories:

| Tag | Meaning |
| --- | --- |
| `HOST` | Measured on host CPU (Python FP32, Python fixed-point reference, or Host C ASan/UBSan). |
| `PHYSICAL_MCU_REPLAY` | Executed on physical Pimoroni Tiny 2350 silicon over USB replay using frozen recorded/synthetic traces. Does **not** claim live physical sensor performance. |
| `PHYSICAL_MCU_LIVE` | Executed on physical Pimoroni Tiny 2350 silicon driving real attached peripherals (e.g., onboard RGB LED GP18/GP19/GP20). |
| `NOT_RUN` / `NOT_MEASURED` | Explicitly omitted due to unavailable hardware or instrumentation (e.g., live Qw/ST IMU capture when no IMU is connected; inline power/mJ measurement without a calibrated power meter). |

### Timing & Isolation Rules
- **Kernel timing vs. End-to-end timing:** `kernel_us` wraps only the inference call using RP2350 hardware `time_us_64()` (independent `clk_ref` 1 MHz timer, unaffected by `clk_sys` frequency). `e2e_us` includes tokenization/parsing, inference, firmware validation, and RGB PWM register update, while excluding serial print formatting.
- **Window detection delay:** For sensor windows (`W=32` @ `50 Hz`, stride `8`), total event detection latency is reported separately from MCU per-window inference latency (`0.64 s` window fill + stride accumulation vs. `~20–50 ms` MCU compute).
- **Clock separation:** All primary benchmarks use **stock 150 MHz (1.10 V)**. The previously validated **250 MHz (1.15 V)** overclock profile is run and reported separately, and firmware returns to stock 150 MHz immediately afterward.
- **Data hygiene:** Splits are frozen and SHA-256 hashed before training. All normalization statistics (`mean`, `std`), abstention logit margins, and anomaly thresholds are fit strictly on training/validation splits — never tuned on test sets.

---

## 4. Optional LoomVerify Integration Boundary

This kit builds and runs with **zero dependency on LoomVerify** or any proprietary package. For developers who also use LoomVerify's formal ONNX accumulator width prover, `embedded/runtime/loom_verify_adapter.h` defines a read-only `LoomVerifyReceipt` struct (`magic = "LNMV"`) that can be verified at load time against a model's `payload_crc32` and target accumulator width (`32` bits on RP2350 `SMLAD`).

> **Scope note:** An accumulator safety receipt proves only bounded integer arithmetic absence of overflow for the covered operators under its declared input range. It does **not** prove task accuracy, generalization, or full-system safety.
