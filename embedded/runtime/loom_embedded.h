/*
 * Copyright 2026 Kai Cianflone.
 * SPDX-License-Identifier: Apache-2.0
 *
 * LoomNano Embedded Runtime — Shared task-agnostic fixed-point transformer engine
 * for RP2350 (ARM Cortex-M33 dual-core + SMLAD SIMD) and host C11 reference builds.
 */
#ifndef LOOM_EMBEDDED_H
#define LOOM_EMBEDDED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_MAGIC              0x4D454E4Cu /* "LNEM" little-endian */
#define LOOM_FORMAT_VERSION     1u

#ifndef LOOM_MAX_D_MODEL
#define LOOM_MAX_D_MODEL        128
#endif
#ifndef LOOM_MAX_D_FF
#define LOOM_MAX_D_FF           256
#endif
#ifndef LOOM_MAX_LAYERS
#define LOOM_MAX_LAYERS         6
#endif
#ifndef LOOM_MAX_CTX
#define LOOM_MAX_CTX            64
#endif
#define LOOM_MAX_HEADS          8
#define LOOM_MAX_OUT_HEADS      4
#define LOOM_MAX_OUT_DIM        32
#define LOOM_MAX_IN_DIM         16

typedef enum {
    LOOM_TASK_RGB_COMMAND        = 1,
    LOOM_TASK_SENSOR_ANOMALY     = 2,
    LOOM_TASK_GESTURE_CLASSIFIER = 3,
    LOOM_TASK_AUTOREG_LM         = 4,
} LoomTaskType;

typedef enum {
    LOOM_QUANT_INT4_PER_ROW = 1, /* Packed 2 nibbles/byte, offset-8 -> [-8..+7], per-row Q14 scale */
    LOOM_QUANT_INT8_PER_ROW = 2, /* Signed int8_t [-127..+127], per-row Q14 scale */
} LoomQuantMode;

typedef enum {
    LOOM_EXEC_SCALAR_1C = 0,
    LOOM_EXEC_SIMD_1C   = 1,
    LOOM_EXEC_SIMD_2C   = 2,
} LoomExecMode;

typedef enum {
    LOOM_OK                     = 0,
    LOOM_ERR_NULL_ARG           = -1,
    LOOM_ERR_BAD_MAGIC          = -2,
    LOOM_ERR_BAD_VERSION        = -3,
    LOOM_ERR_BAD_CRC            = -4,
    LOOM_ERR_BAD_DIMS           = -5,
    LOOM_ERR_BAD_QUANT          = -6,
    LOOM_ERR_BAD_TASK           = -7,
    LOOM_ERR_TRUNCATED          = -8,
    LOOM_ERR_SEQ_LEN            = -9,
    LOOM_ERR_IN_RANGE           = -10,
    LOOM_ERR_WORKSPACE_SMALL    = -11,
} LoomStatus;

#define LOOM_FLAG_CAUSAL        (1u << 0)
#define LOOM_FLAG_HAS_INPUT_STEM (1u << 1)

/* Binary header at offset 0 of every LNEM model blob (64 bytes, 4-byte aligned). */
typedef struct {
    uint32_t magic;
    uint16_t version;
    uint16_t task_type;
    uint16_t quant_mode;
    uint16_t flags;
    uint16_t d_model;
    uint16_t n_heads;
    uint16_t d_ff;
    uint16_t n_layers;
    uint16_t max_ctx;
    uint16_t vocab_size;      /* Discrete vocab size if !HAS_INPUT_STEM */
    uint16_t in_dim;          /* Continuous input channels if HAS_INPUT_STEM */
    uint16_t n_out_heads;     /* 1..LOOM_MAX_OUT_HEADS */
    uint16_t out_dims[LOOM_MAX_OUT_HEADS];
    uint32_t rope_theta_q8;   /* RoPE base * 256 (e.g. 100.0 -> 25600) */
    uint32_t threshold_q12;   /* Validated task threshold (confidence margin or anomaly score) */
    uint32_t payload_bytes;   /* Bytes following this 64-byte header */
    uint32_t payload_crc32;   /* Standard IEEE CRC-32 over payload bytes */
    uint32_t param_count;     /* Exact trainable parameter count */
    uint32_t reserved;
    uint32_t reserved2;
} LoomModelHeader;

/* Pointer table into a validated flash/RAM LNEM blob (zero-copy weight access). */
typedef struct {
    const int32_t *scales;    /* [rows] Q14 scale: (w_scale * (2048/127) * 16384) */
    const uint8_t *codes;     /* INT4: rows * (cols/2) bytes; INT8: rows * cols bytes */
    uint16_t rows;
    uint16_t cols;
} LoomLinearView;

typedef struct {
    const int32_t *attn_norm; /* [d_model] Q12 */
    const int32_t *ff_norm;   /* [d_model] Q12 */
    LoomLinearView qkv;       /* [3*d_model, d_model] */
    LoomLinearView out;       /* [d_model, d_model] */
    LoomLinearView gate_up;   /* [2*d_ff, d_model] */
    LoomLinearView down;      /* [d_model, d_ff] */
} LoomLayerView;

typedef struct {
    LoomModelHeader hdr;
    const uint8_t *blob;
    size_t blob_bytes;
    /* Either token_emb [vocab_size * d_model] Q12 OR stem_w [d_model * in_dim] + stem_b [d_model] Q12 */
    const int16_t *token_emb;
    const int16_t *stem_w;
    const int16_t *stem_b;
    /* Optional input normalization stats (Q12 mean & inv_std) for continuous tasks */
    const int32_t *norm_mean_q12;
    const int32_t *norm_inv_std_q12;
    LoomLayerView layers[LOOM_MAX_LAYERS];
    const int32_t *final_norm; /* [d_model] Q12 */
    /* Output heads: dense Q12 weights [out_dim * d_model] + bias [out_dim] */
    const int16_t *head_w[LOOM_MAX_OUT_HEADS];
    const int32_t *head_b[LOOM_MAX_OUT_HEADS];
} LoomModel;

/* Fixed-size static working arena (zero malloc). */
typedef struct {
    int32_t hidden[LOOM_MAX_CTX * LOOM_MAX_D_MODEL]; /* Sequence hidden states Q12 */
    int32_t q_buf[LOOM_MAX_CTX * LOOM_MAX_D_MODEL];  /* Full-seq Q Q12 */
    int32_t k_buf[LOOM_MAX_CTX * LOOM_MAX_D_MODEL];  /* Full-seq K Q12 */
    int32_t v_buf[LOOM_MAX_CTX * LOOM_MAX_D_MODEL];  /* Full-seq V Q12 */
    int32_t cos_t[LOOM_MAX_CTX][LOOM_MAX_D_MODEL / 2];
    int32_t sin_t[LOOM_MAX_CTX][LOOM_MAX_D_MODEL / 2];
    int32_t xn[LOOM_MAX_D_MODEL];
    int32_t xq[LOOM_MAX_D_FF];
    uint32_t xqp[LOOM_MAX_D_FF / 2];
    int32_t tmp_out[3 * LOOM_MAX_D_MODEL > 2 * LOOM_MAX_D_FF ? 3 * LOOM_MAX_D_MODEL : 2 * LOOM_MAX_D_FF];
    int32_t attn_out[LOOM_MAX_D_MODEL];
    int32_t act[LOOM_MAX_D_FF];
    int32_t scores[LOOM_MAX_CTX];
    int32_t pooled[LOOM_MAX_D_MODEL];
    int32_t normed[LOOM_MAX_CTX * LOOM_MAX_IN_DIM];
    int32_t rope_cached_theta_q8;
    uint16_t rope_cached_head_dim;
    uint16_t rope_cached_ctx;
    uint32_t sat_clamp_count; /* Telemetry: count of explicit saturations */
} LoomWorkspace;

/* Output structure for classification / multi-head tasks. */
typedef struct {
    int32_t logits[LOOM_MAX_OUT_HEADS][LOOM_MAX_OUT_DIM];
    uint16_t pred_class[LOOM_MAX_OUT_HEADS];
    int32_t top1_logit[LOOM_MAX_OUT_HEADS];
    int32_t top2_logit[LOOM_MAX_OUT_HEADS];
    int32_t margin_q12[LOOM_MAX_OUT_HEADS];
    uint32_t sat_clamp_count;
} LoomClassResult;

/* Output structure for causal sensor forecasting / anomaly detection. */
typedef struct {
    int32_t mse_q12;              /* Mean squared prediction error in Q12 across steps & channels */
    int32_t max_step_err_q12;     /* Peak single-step squared error in Q12 */
    int32_t last_pred_q12[LOOM_MAX_IN_DIM];
    bool is_anomaly;              /* mse_q12 >= model->hdr.threshold_q12 */
    uint32_t sat_clamp_count;
} LoomAnomalyResult;

/* Lifecycle & Integrity */
void loom_runtime_init(void);
uint32_t loom_crc32(const void *data, size_t len);
LoomStatus loom_model_init(LoomModel *m, const uint8_t *blob, size_t blob_bytes);
void loom_workspace_reset(LoomWorkspace *ws);

/* Optional dual-core worker hook (RP2350 launches Core 1; host is a no-op). */
void loom_multicore_init(void);
void loom_multicore_wait_idle(void);

/* Core inference entry points */
LoomStatus loom_infer_tokens_classify(
    const LoomModel *m,
    LoomWorkspace *ws,
    const uint16_t *tokens,
    uint16_t seq_len,
    LoomExecMode exec_mode,
    LoomClassResult *out
);

LoomStatus loom_infer_series_classify(
    const LoomModel *m,
    LoomWorkspace *ws,
    const int32_t *series_q12, /* [seq_len * in_dim] raw Q12 sensor values (normalized inside) */
    uint16_t seq_len,
    LoomExecMode exec_mode,
    LoomClassResult *out
);

LoomStatus loom_infer_series_anomaly(
    const LoomModel *m,
    LoomWorkspace *ws,
    const int32_t *series_q12, /* [seq_len * in_dim] raw Q12 sensor values (normalized inside) */
    uint16_t seq_len,
    LoomExecMode exec_mode,
    LoomAnomalyResult *out
);

/* Direct low-level kernel entry points (for unit/differential numerical tests) */
void loom_matvec_int4_scalar(const uint8_t *codes, const int32_t *scales, const int32_t *xq,
                             int32_t *out, int r0, int r1, int cols, int32_t act_peak);
void loom_matvec_int4_simd(const uint8_t *codes, const int32_t *scales, const uint32_t *xqp,
                           int32_t *out, int r0, int r1, int cols, int32_t act_peak);
void loom_matvec_int8_scalar(const uint8_t *codes, const int32_t *scales, const int32_t *xq,
                             int32_t *out, int r0, int r1, int cols, int32_t act_peak);
void loom_matvec_int8_simd(const uint8_t *codes, const int32_t *scales, const uint32_t *xqp,
                           int32_t *out, int r0, int r1, int cols, int32_t act_peak);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_EMBEDDED_H */
