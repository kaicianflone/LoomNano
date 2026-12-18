/*
 * Copyright 2026 Kai Cianflone.
 * SPDX-License-Identifier: Apache-2.0
 *
 * LoomNano Embedded Runtime — Shared fixed-point transformer runtime.
 *
 * Compiles cleanly for:
 *  - RP2350 ARM Cortex-M33 (Pico SDK, dual-core WFE/SEV mailbox, SMLAD SIMD,
 *    SRAM-resident .time_critical kernels, zero dynamic allocation)
 *  - Host C11 reference (-Wall -Wextra -Werror -fsanitize=address,undefined)
 *
 * Design guarantees:
 *  - Zero malloc / heap allocations inside inference or model init.
 *  - Strict header, version, dimension, range, and IEEE CRC-32 validation.
 *  - Explicit int64_t dequantization scaling (no int32_t scale-multiply overflow).
 *  - Explicit saturation counters for overflow/clamp visibility.
 *  - Switchable SCALAR_1C / SIMD_1C / SIMD_2C execution with bit-exact parity.
 */
#include "loom_embedded.h"

#include <math.h>
#include <string.h>

_Static_assert(sizeof(LoomModelHeader) == 64, "LoomModelHeader must be 64 bytes");

#if defined(PICO_ON_DEVICE) && PICO_ON_DEVICE
#include "hardware/sync.h"
#include "pico/multicore.h"
#include "pico/platform.h"
#define LOOM_SRAM_FN __attribute__((noinline, section(".time_critical.loom")))
#define LOOM_HAS_MULTICORE 1
#else
#define LOOM_SRAM_FN
#define LOOM_HAS_MULTICORE 0
#endif

#if defined(__ARM_FEATURE_DSP)
static inline int32_t loom_smlad(uint32_t a, uint32_t b, int32_t acc) {
    int32_t res;
    __asm__ volatile ("smlad %0, %1, %2, %3" : "=r"(res) : "r"(a), "r"(b), "r"(acc));
    return res;
}
#else
static inline int32_t loom_smlad(uint32_t a, uint32_t b, int32_t acc) {
    int16_t a0 = (int16_t)(a & 0xFFFFu);
    int16_t a1 = (int16_t)(a >> 16);
    int16_t b0 = (int16_t)(b & 0xFFFFu);
    int16_t b1 = (int16_t)(b >> 16);
    return acc + (int32_t)a0 * (int32_t)b0 + (int32_t)a1 * (int32_t)b1;
}
#endif

/* Lookup tables initialized once by loom_runtime_init(). */
static uint32_t g_lut_int4_pair[256];
static int32_t  g_exp_lut[512];
static int32_t  g_sig_lut[512];
static bool     g_luts_ready = false;

static inline int32_t loom_sat_q12(int64_t v, uint32_t *sat_cnt) {
    const int64_t LIM = 32767ll * 4096ll; /* +/- 32767.0 in Q12 (safe headroom before i32) */
    if (v > LIM) {
        if (sat_cnt) (*sat_cnt)++;
        return (int32_t)LIM;
    }
    if (v < -LIM) {
        if (sat_cnt) (*sat_cnt)++;
        return (int32_t)(-LIM);
    }
    return (int32_t)v;
}

static inline int32_t loom_abs32(int32_t v) {
    return (v < 0) ? -v : v;
}

void loom_runtime_init(void) {
    if (g_luts_ready) return;
    for (int b = 0; b < 256; b++) {
        int16_t lo = (int16_t)((b & 15) - 8);
        int16_t hi = (int16_t)((b >> 4) - 8);
        g_lut_int4_pair[b] = ((uint32_t)(uint16_t)hi << 16) | (uint16_t)lo;
    }
    for (int i = 0; i < 512; i++) {
        g_exp_lut[i] = (int32_t)lrintf(expf(-(float)i / 32.0f) * 16384.0f);
        g_sig_lut[i] = (int32_t)lrintf((1.0f / (1.0f + expf(-((float)i - 256.0f) / 32.0f))) * 4096.0f);
    }
    g_luts_ready = true;
}

uint32_t loom_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c ^= p[i];
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
        }
    }
    return ~c;
}

/* -------------------- Quantization & RMSNorm Helpers -------------------- */

static void LOOM_SRAM_FN rmsnorm_q12(const int32_t *x, const int32_t *w, int32_t *dst, int n) {
    int32_t pk = 0;
    for (int i = 0; i < n; i++) {
        int32_t v = loom_abs32(x[i]);
        if (v > pk) pk = v;
    }
    int sh = 0;
    if (pk > 3072)  sh = 2;
    if (pk > 12288) sh = 4;
    if (pk > 49152) sh = 6;
    if (pk > 196608) sh = 8;

    int64_t s = 0;
    for (int i = 0; i < n; i++) {
        int32_t v = x[i] >> sh;
        s += (int64_t)v * (int64_t)v;
    }
    int64_t mean64 = s / (int64_t)n;
    int32_t mean = (mean64 > 0x7FFFFFFFll) ? 0x7FFFFFFF : (int32_t)mean64;
    int boost = 0;
    if (mean < 16777216) {
        mean <<= 6;
        boost = 3;
    }
    if (mean < 1) mean = 1;

    int32_t r = 1;
    int32_t tmp = mean;
    while (tmp > 3) {
        tmp >>= 2;
        r <<= 1;
    }
    for (int k = 0; k < 6; k++) {
        r = (r + mean / r) >> 1;
    }
    if (r < 1) r = 1;

    int shift_num = 24 - sh + boost;
    int32_t inv_q12 = (shift_num >= 31) ? 0x7FFFFFFF : (int32_t)((1ll << shift_num) / (int64_t)r);
    for (int i = 0; i < n; i++) {
        int64_t t = ((int64_t)x[i] * (int64_t)inv_q12) >> 12;
        dst[i] = (int32_t)((t * (int64_t)w[i]) >> 12);
    }
}

static int32_t LOOM_SRAM_FN quant_act_i8(const int32_t *x, int32_t *xq, uint32_t *xqp, int n) {
    int32_t pk = 0;
    for (int i = 0; i < n; i++) {
        int32_t v = loom_abs32(x[i]);
        if (v > pk) pk = v;
    }
    if (pk < 1) {
        for (int i = 0; i < n; i++) xq[i] = 0;
        for (int i = 0; i < (n >> 1); i++) xqp[i] = 0;
        return 0;
    }
    int64_t half = (int64_t)pk >> 1;
    for (int i = 0; i < n; i += 2) {
        int64_t v0 = (int64_t)x[i] * 127ll;
        int32_t q0 = (v0 >= 0) ? (int32_t)((v0 + half) / pk) : -(int32_t)((half - v0) / pk);
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;

        int64_t v1 = (int64_t)x[i + 1] * 127ll;
        int32_t q1 = (v1 >= 0) ? (int32_t)((v1 + half) / pk) : -(int32_t)((half - v1) / pk);
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;

        xq[i] = q0;
        xq[i + 1] = q1;
        xqp[i >> 1] = ((uint32_t)(uint16_t)(int16_t)q1 << 16) | (uint16_t)(int16_t)q0;
    }
    return pk;
}

/* -------------------- Quantized Matvec Kernels (INT4 & INT8) -------------------- */

void LOOM_SRAM_FN loom_matvec_int4_scalar(
    const uint8_t *codes, const int32_t *scales, const int32_t *xq,
    int32_t *out, int r0, int r1, int cols, int32_t act_peak
) {
    if (act_peak == 0) {
        for (int r = r0; r < r1; r++) out[r] = 0;
        return;
    }
    int half = cols >> 1;
    const uint8_t *p = codes + r0 * half;
    for (int r = r0; r < r1; r++) {
        int32_t acc = 0;
        for (int j = 0; j < half; j++) {
            uint8_t b = p[j];
            int32_t w0 = (int32_t)(b & 15u) - 8;
            int32_t w1 = (int32_t)(b >> 4) - 8;
            acc += w0 * xq[2 * j] + w1 * xq[2 * j + 1];
        }
        p += half;
        int64_t mul = ((int64_t)act_peak * (int64_t)scales[r] + 8192ll) >> 14;
        out[r] = (int32_t)(((int64_t)acc * mul) >> 11);
    }
}

void LOOM_SRAM_FN loom_matvec_int4_simd(
    const uint8_t *codes, const int32_t *scales, const uint32_t *xqp,
    int32_t *out, int r0, int r1, int cols, int32_t act_peak
) {
    if (act_peak == 0) {
        for (int r = r0; r < r1; r++) out[r] = 0;
        return;
    }
    int half = cols >> 1;
    const uint8_t *p = codes + r0 * half;
    const uint32_t *lut = g_lut_int4_pair;
    for (int r = r0; r < r1; r++) {
        int32_t acc = 0;
        int j = 0;
        for (; j + 4 <= half; j += 4) {
            uint32_t w4;
            memcpy(&w4, p + j, 4);
            acc = loom_smlad(lut[w4 & 0xFFu], xqp[j], acc);
            acc = loom_smlad(lut[(w4 >> 8) & 0xFFu], xqp[j + 1], acc);
            acc = loom_smlad(lut[(w4 >> 16) & 0xFFu], xqp[j + 2], acc);
            acc = loom_smlad(lut[w4 >> 24], xqp[j + 3], acc);
        }
        for (; j < half; j++) {
            acc = loom_smlad(lut[p[j]], xqp[j], acc);
        }
        p += half;
        int64_t mul = ((int64_t)act_peak * (int64_t)scales[r] + 8192ll) >> 14;
        out[r] = (int32_t)(((int64_t)acc * mul) >> 11);
    }
}

void LOOM_SRAM_FN loom_matvec_int8_scalar(
    const uint8_t *codes, const int32_t *scales, const int32_t *xq,
    int32_t *out, int r0, int r1, int cols, int32_t act_peak
) {
    if (act_peak == 0) {
        for (int r = r0; r < r1; r++) out[r] = 0;
        return;
    }
    const int8_t *p = (const int8_t *)codes + r0 * cols;
    for (int r = r0; r < r1; r++) {
        int32_t acc = 0;
        for (int j = 0; j < cols; j++) {
            acc += (int32_t)p[j] * xq[j];
        }
        p += cols;
        int64_t mul = ((int64_t)act_peak * (int64_t)scales[r] + 8192ll) >> 14;
        out[r] = (int32_t)(((int64_t)acc * mul) >> 11);
    }
}

void LOOM_SRAM_FN loom_matvec_int8_simd(
    const uint8_t *codes, const int32_t *scales, const uint32_t *xqp,
    int32_t *out, int r0, int r1, int cols, int32_t act_peak
) {
    if (act_peak == 0) {
        for (int r = r0; r < r1; r++) out[r] = 0;
        return;
    }
    int half = cols >> 1;
    const int8_t *p = (const int8_t *)codes + r0 * cols;
    for (int r = r0; r < r1; r++) {
        int32_t acc = 0;
        for (int j = 0; j < half; j++) {
            int16_t w0 = (int16_t)p[2 * j];
            int16_t w1 = (int16_t)p[2 * j + 1];
            uint32_t wp = ((uint32_t)(uint16_t)w1 << 16) | (uint16_t)w0;
            acc = loom_smlad(wp, xqp[j], acc);
        }
        p += cols;
        int64_t mul = ((int64_t)act_peak * (int64_t)scales[r] + 8192ll) >> 14;
        out[r] = (int32_t)(((int64_t)acc * mul) >> 11);
    }
}

/* -------------------- Dual-Core Mailbox (RP2350 Core 1) -------------------- */

enum {
    MC_IDLE = 0,
    MC_INT4_SIMD = 1,
    MC_INT8_SIMD = 2,
};

typedef struct {
    volatile uint32_t cmd;
    const uint8_t *codes;
    const int32_t *scales;
    const uint32_t *xqp;
    int32_t *out;
    int r0, r1, cols;
    int32_t act_peak;
} LoomMailbox;

static LoomMailbox g_mc;
static bool g_mc_started = false;

#if LOOM_HAS_MULTICORE
static void LOOM_SRAM_FN loom_core1_entry(void) {
    while (true) {
        uint32_t cmd = g_mc.cmd;
        if (cmd == MC_IDLE) {
            __wfe();
            continue;
        }
        __dmb();
        if (cmd == MC_INT4_SIMD) {
            loom_matvec_int4_simd(g_mc.codes, g_mc.scales, g_mc.xqp, g_mc.out,
                                  g_mc.r0, g_mc.r1, g_mc.cols, g_mc.act_peak);
        } else if (cmd == MC_INT8_SIMD) {
            loom_matvec_int8_simd(g_mc.codes, g_mc.scales, g_mc.xqp, g_mc.out,
                                  g_mc.r0, g_mc.r1, g_mc.cols, g_mc.act_peak);
        }
        __dmb();
        g_mc.cmd = MC_IDLE;
        __sev();
    }
}
#endif

void loom_multicore_init(void) {
    if (g_mc_started) return;
    g_mc.cmd = MC_IDLE;
#if LOOM_HAS_MULTICORE
    multicore_launch_core1(loom_core1_entry);
#endif
    g_mc_started = true;
}

void loom_multicore_wait_idle(void) {
#if LOOM_HAS_MULTICORE
    while (g_mc.cmd != MC_IDLE) {
        __wfe();
    }
    __dmb();
#endif
}

static void LOOM_SRAM_FN dispatch_linear(
    const LoomLinearView *lv, uint16_t quant_mode,
    const int32_t *xq, const uint32_t *xqp, int32_t *out,
    int32_t act_peak, LoomExecMode exec_mode
) {
    int rows = lv->rows;
    int cols = lv->cols;
    if (exec_mode == LOOM_EXEC_SCALAR_1C) {
        if (quant_mode == LOOM_QUANT_INT4_PER_ROW) {
            loom_matvec_int4_scalar(lv->codes, lv->scales, xq, out, 0, rows, cols, act_peak);
        } else {
            loom_matvec_int8_scalar(lv->codes, lv->scales, xq, out, 0, rows, cols, act_peak);
        }
        return;
    }

#if LOOM_HAS_MULTICORE
    if (exec_mode == LOOM_EXEC_SIMD_2C && g_mc_started && rows >= 8) {
        int half = rows >> 1;
        g_mc.codes = lv->codes;
        g_mc.scales = lv->scales;
        g_mc.xqp = xqp;
        g_mc.out = out;
        g_mc.r0 = half;
        g_mc.r1 = rows;
        g_mc.cols = cols;
        g_mc.act_peak = act_peak;
        __dmb();
        g_mc.cmd = (quant_mode == LOOM_QUANT_INT4_PER_ROW) ? MC_INT4_SIMD : MC_INT8_SIMD;
        __sev();

        if (quant_mode == LOOM_QUANT_INT4_PER_ROW) {
            loom_matvec_int4_simd(lv->codes, lv->scales, xqp, out, 0, half, cols, act_peak);
        } else {
            loom_matvec_int8_simd(lv->codes, lv->scales, xqp, out, 0, half, cols, act_peak);
        }
        while (g_mc.cmd != MC_IDLE) {
            __wfe();
        }
        __dmb();
        return;
    }
#endif

    if (quant_mode == LOOM_QUANT_INT4_PER_ROW) {
        loom_matvec_int4_simd(lv->codes, lv->scales, xqp, out, 0, rows, cols, act_peak);
    } else {
        loom_matvec_int8_simd(lv->codes, lv->scales, xqp, out, 0, rows, cols, act_peak);
    }
}

/* -------------------- Model Validation & Parsing -------------------- */

static size_t align4(size_t n) {
    return (n + 3u) & ~3u;
}

static size_t linear_blob_bytes(uint16_t quant_mode, uint16_t rows, uint16_t cols) {
    size_t scale_b = (size_t)rows * 4u;
    size_t code_b = (quant_mode == LOOM_QUANT_INT4_PER_ROW)
        ? ((size_t)rows * ((size_t)cols >> 1))
        : ((size_t)rows * (size_t)cols);
    return scale_b + align4(code_b);
}

static bool take_linear(const uint8_t *base, size_t limit, size_t *off,
                        uint16_t quant_mode, uint16_t rows, uint16_t cols,
                        LoomLinearView *lv) {
    size_t need = linear_blob_bytes(quant_mode, rows, cols);
    if (*off + need > limit) return false;
    lv->scales = (const int32_t *)(base + *off);
    *off += (size_t)rows * 4u;
    lv->codes = base + *off;
    size_t code_b = (quant_mode == LOOM_QUANT_INT4_PER_ROW)
        ? ((size_t)rows * ((size_t)cols >> 1))
        : ((size_t)rows * (size_t)cols);
    *off += align4(code_b);
    lv->rows = rows;
    lv->cols = cols;
    return true;
}

LoomStatus loom_model_init(LoomModel *m, const uint8_t *blob, size_t blob_bytes) {
    if (!m || !blob) return LOOM_ERR_NULL_ARG;
    loom_runtime_init();
    memset(m, 0, sizeof(*m));

    if (blob_bytes < sizeof(LoomModelHeader)) return LOOM_ERR_TRUNCATED;
    memcpy(&m->hdr, blob, sizeof(LoomModelHeader));

    if (m->hdr.magic != LOOM_MAGIC) return LOOM_ERR_BAD_MAGIC;
    if (m->hdr.version != LOOM_FORMAT_VERSION) return LOOM_ERR_BAD_VERSION;
    if (m->hdr.quant_mode != LOOM_QUANT_INT4_PER_ROW &&
        m->hdr.quant_mode != LOOM_QUANT_INT8_PER_ROW) {
        return LOOM_ERR_BAD_QUANT;
    }
    if (m->hdr.task_type < LOOM_TASK_RGB_COMMAND ||
        m->hdr.task_type > LOOM_TASK_AUTOREG_LM) {
        return LOOM_ERR_BAD_TASK;
    }

    uint16_t d = m->hdr.d_model;
    uint16_t h = m->hdr.n_heads;
    uint16_t ff = m->hdr.d_ff;
    uint16_t nl = m->hdr.n_layers;
    uint16_t ctx = m->hdr.max_ctx;
    if (d == 0 || d > LOOM_MAX_D_MODEL || (d & 7u) != 0) return LOOM_ERR_BAD_DIMS;
    if (h == 0 || h > LOOM_MAX_HEADS || (d % h) != 0 || ((d / h) & 1u) != 0) return LOOM_ERR_BAD_DIMS;
    if (ff == 0 || ff > LOOM_MAX_D_FF || (ff & 7u) != 0) return LOOM_ERR_BAD_DIMS;
    if (nl == 0 || nl > LOOM_MAX_LAYERS) return LOOM_ERR_BAD_DIMS;
    if (ctx == 0 || ctx > LOOM_MAX_CTX) return LOOM_ERR_BAD_DIMS;
    if (m->hdr.n_out_heads == 0 || m->hdr.n_out_heads > LOOM_MAX_OUT_HEADS) return LOOM_ERR_BAD_DIMS;
    for (uint16_t i = 0; i < m->hdr.n_out_heads; i++) {
        if (m->hdr.out_dims[i] == 0 || m->hdr.out_dims[i] > LOOM_MAX_OUT_DIM) {
            return LOOM_ERR_BAD_DIMS;
        }
    }

    size_t total_expected = sizeof(LoomModelHeader) + (size_t)m->hdr.payload_bytes;
    if (blob_bytes < total_expected) return LOOM_ERR_TRUNCATED;

    uint32_t crc = loom_crc32(blob + sizeof(LoomModelHeader), m->hdr.payload_bytes);
    if (crc != m->hdr.payload_crc32) return LOOM_ERR_BAD_CRC;

    m->blob = blob;
    m->blob_bytes = total_expected;
    size_t off = sizeof(LoomModelHeader);

    if (m->hdr.flags & LOOM_FLAG_HAS_INPUT_STEM) {
        if (m->hdr.in_dim == 0 || m->hdr.in_dim > LOOM_MAX_IN_DIM) return LOOM_ERR_BAD_DIMS;
        size_t norm_b = (size_t)m->hdr.in_dim * 4u;
        size_t sw_b = align4((size_t)d * (size_t)m->hdr.in_dim * 2u);
        size_t sb_b = align4((size_t)d * 2u);
        if (off + 2u * norm_b + sw_b + sb_b > total_expected) return LOOM_ERR_TRUNCATED;
        m->norm_mean_q12 = (const int32_t *)(blob + off); off += norm_b;
        m->norm_inv_std_q12 = (const int32_t *)(blob + off); off += norm_b;
        m->stem_w = (const int16_t *)(blob + off); off += sw_b;
        m->stem_b = (const int16_t *)(blob + off); off += sb_b;
    } else {
        if (m->hdr.vocab_size == 0) return LOOM_ERR_BAD_DIMS;
        size_t emb_b = align4((size_t)m->hdr.vocab_size * (size_t)d * 2u);
        if (off + emb_b > total_expected) return LOOM_ERR_TRUNCATED;
        m->token_emb = (const int16_t *)(blob + off); off += emb_b;
    }

    for (uint16_t l = 0; l < nl; l++) {
        size_t nw_b = (size_t)d * 4u;
        if (off + 2u * nw_b > total_expected) return LOOM_ERR_TRUNCATED;
        m->layers[l].attn_norm = (const int32_t *)(blob + off); off += nw_b;
        m->layers[l].ff_norm   = (const int32_t *)(blob + off); off += nw_b;
        if (!take_linear(blob, total_expected, &off, m->hdr.quant_mode, (uint16_t)(3u * d), d, &m->layers[l].qkv))
            return LOOM_ERR_TRUNCATED;
        if (!take_linear(blob, total_expected, &off, m->hdr.quant_mode, d, d, &m->layers[l].out))
            return LOOM_ERR_TRUNCATED;
        if (!take_linear(blob, total_expected, &off, m->hdr.quant_mode, (uint16_t)(2u * ff), d, &m->layers[l].gate_up))
            return LOOM_ERR_TRUNCATED;
        if (!take_linear(blob, total_expected, &off, m->hdr.quant_mode, d, ff, &m->layers[l].down))
            return LOOM_ERR_TRUNCATED;
    }

    if (off + (size_t)d * 4u > total_expected) return LOOM_ERR_TRUNCATED;
    m->final_norm = (const int32_t *)(blob + off); off += (size_t)d * 4u;

    for (uint16_t hi = 0; hi < m->hdr.n_out_heads; hi++) {
        uint16_t od = m->hdr.out_dims[hi];
        size_t hw_b = align4((size_t)od * (size_t)d * 2u);
        size_t hb_b = (size_t)od * 4u;
        if (off + hw_b + hb_b > total_expected) return LOOM_ERR_TRUNCATED;
        m->head_w[hi] = (const int16_t *)(blob + off); off += hw_b;
        m->head_b[hi] = (const int32_t *)(blob + off); off += hb_b;
    }

    if (off != total_expected) return LOOM_ERR_TRUNCATED;
    return LOOM_OK;
}

void loom_workspace_reset(LoomWorkspace *ws) {
    if (!ws) return;
    memset(ws, 0, sizeof(*ws));
}

/* -------------------- Transformer Backbone (Shared) -------------------- */

static void ensure_rope_tables(const LoomModel *m, LoomWorkspace *ws) {
    uint16_t hd = (uint16_t)(m->hdr.d_model / m->hdr.n_heads);
    if (ws->rope_cached_theta_q8 == (int32_t)m->hdr.rope_theta_q8 &&
        ws->rope_cached_head_dim == hd &&
        ws->rope_cached_ctx >= m->hdr.max_ctx) {
        return;
    }
    float theta = (float)m->hdr.rope_theta_q8 / 256.0f;
    if (theta < 1.0f) theta = 100.0f;
    int half_hd = (int)(hd >> 1);
    for (int pos = 0; pos < (int)m->hdr.max_ctx; pos++) {
        for (int k = 0; k < half_hd; k++) {
            float fr = powf(theta, -(float)(k * 2) / (float)hd);
            ws->cos_t[pos][k] = (int32_t)lrintf(cosf((float)pos * fr) * 4096.0f);
            ws->sin_t[pos][k] = (int32_t)lrintf(sinf((float)pos * fr) * 4096.0f);
        }
    }
    ws->rope_cached_theta_q8 = (int32_t)m->hdr.rope_theta_q8;
    ws->rope_cached_head_dim = hd;
    ws->rope_cached_ctx = m->hdr.max_ctx;
}

static void LOOM_SRAM_FN run_transformer_layers(
    const LoomModel *m, LoomWorkspace *ws, uint16_t seq_len, LoomExecMode exec_mode
) {
    int d = (int)m->hdr.d_model;
    int nh = (int)m->hdr.n_heads;
    int hd = d / nh;
    int half_hd = hd >> 1;
    int ff = (int)m->hdr.d_ff;
    int nl = (int)m->hdr.n_layers;
    bool causal = (m->hdr.flags & LOOM_FLAG_CAUSAL) != 0;

    /* Precompute 1/sqrt(head_dim) in Q12 */
    int32_t inv_sqrt_hd_q12 = (int32_t)lrintf((1.0f / sqrtf((float)hd)) * 4096.0f);

    for (int li = 0; li < nl; li++) {
        const LoomLayerView *L = &m->layers[li];

        /* 1. Project Q, K, V for every position and apply RoPE to Q and K */
        for (int t = 0; t < (int)seq_len; t++) {
            int32_t *xt = ws->hidden + t * d;
            rmsnorm_q12(xt, L->attn_norm, ws->xn, d);
            int32_t pk = quant_act_i8(ws->xn, ws->xq, ws->xqp, d);
            dispatch_linear(&L->qkv, m->hdr.quant_mode, ws->xq, ws->xqp, ws->tmp_out, pk, exec_mode);

            int32_t *qt = ws->q_buf + t * d;
            int32_t *kt = ws->k_buf + t * d;
            int32_t *vt = ws->v_buf + t * d;
            memcpy(qt, ws->tmp_out, (size_t)d * sizeof(int32_t));
            memcpy(kt, ws->tmp_out + d, (size_t)d * sizeof(int32_t));
            memcpy(vt, ws->tmp_out + 2 * d, (size_t)d * sizeof(int32_t));

            const int32_t *c = ws->cos_t[t];
            const int32_t *s = ws->sin_t[t];
            for (int h = 0; h < nh; h++) {
                int o = h * hd;
                for (int i = 0; i < half_hd; i++) {
                    int32_t ci = c[i], si = s[i];
                    int32_t q0 = qt[o + i], q1 = qt[o + i + half_hd];
                    qt[o + i]           = (int32_t)(((int64_t)q0 * ci - (int64_t)q1 * si) >> 12);
                    qt[o + i + half_hd] = (int32_t)(((int64_t)q1 * ci + (int64_t)q0 * si) >> 12);
                    int32_t k0 = kt[o + i], k1 = kt[o + i + half_hd];
                    kt[o + i]           = (int32_t)(((int64_t)k0 * ci - (int64_t)k1 * si) >> 12);
                    kt[o + i + half_hd] = (int32_t)(((int64_t)k1 * ci + (int64_t)k0 * si) >> 12);
                }
            }
        }

        /* 2. Multi-head attention + output projection + SwiGLU FFN per position */
        for (int t = 0; t < (int)seq_len; t++) {
            int max_p = causal ? (t + 1) : (int)seq_len;
            const int32_t *qt = ws->q_buf + t * d;

            for (int h = 0; h < nh; h++) {
                int o = h * hd;
                int32_t m_sc = -1000000000;
                for (int p = 0; p < max_p; p++) {
                    const int32_t *kp = ws->k_buf + p * d + o;
                    int64_t dot = 0;
                    for (int i = 0; i < hd; i++) {
                        dot += ((int64_t)qt[o + i] * (int64_t)kp[i]) >> 12;
                    }
                    int32_t sc = (int32_t)((dot * (int64_t)inv_sqrt_hd_q12) >> 12);
                    ws->scores[p] = sc;
                    if (sc > m_sc) m_sc = sc;
                }
                int32_t sum_e = 0;
                for (int p = 0; p < max_p; p++) {
                    int32_t diff = m_sc - ws->scores[p];
                    int idx = (diff < 0) ? 0 : (diff >> 7);
                    int32_t ev = (idx >= 512) ? 0 : g_exp_lut[idx];
                    ws->scores[p] = ev;
                    sum_e += ev;
                }
                if (sum_e < 1) sum_e = 1;
                int32_t *ao = ws->attn_out + o;
                for (int i = 0; i < hd; i++) ao[i] = 0;
                for (int p = 0; p < max_p; p++) {
                    int32_t w = (int32_t)(((int64_t)ws->scores[p] << 12) / (int64_t)sum_e);
                    if (w) {
                        const int32_t *vp = ws->v_buf + p * d + o;
                        for (int i = 0; i < hd; i++) {
                            ao[i] += (int32_t)(((int64_t)w * (int64_t)vp[i]) >> 12);
                        }
                    }
                }
            }

            /* Output projection + residual */
            int32_t pk = quant_act_i8(ws->attn_out, ws->xq, ws->xqp, d);
            dispatch_linear(&L->out, m->hdr.quant_mode, ws->xq, ws->xqp, ws->tmp_out, pk, exec_mode);
            int32_t *xt = ws->hidden + t * d;
            for (int i = 0; i < d; i++) {
                xt[i] = loom_sat_q12((int64_t)xt[i] + (int64_t)ws->tmp_out[i], &ws->sat_clamp_count);
            }

            /* SwiGLU FFN + residual */
            rmsnorm_q12(xt, L->ff_norm, ws->xn, d);
            pk = quant_act_i8(ws->xn, ws->xq, ws->xqp, d);
            dispatch_linear(&L->gate_up, m->hdr.quant_mode, ws->xq, ws->xqp, ws->tmp_out, pk, exec_mode);
            for (int i = 0; i < ff; i++) {
                int32_t gv = ws->tmp_out[i];
                int32_t uv = ws->tmp_out[ff + i];
                int idx = (gv >> 7) + 256;
                int32_t sig = (idx < 0) ? 0 : (idx > 511 ? 4096 : g_sig_lut[idx]);
                int64_t silu = ((int64_t)gv * (int64_t)sig) >> 12;
                ws->act[i] = loom_sat_q12((silu * (int64_t)uv) >> 12, &ws->sat_clamp_count);
            }
            pk = quant_act_i8(ws->act, ws->xq, ws->xqp, ff);
            dispatch_linear(&L->down, m->hdr.quant_mode, ws->xq, ws->xqp, ws->tmp_out, pk, exec_mode);
            for (int i = 0; i < d; i++) {
                xt[i] = loom_sat_q12((int64_t)xt[i] + (int64_t)ws->tmp_out[i], &ws->sat_clamp_count);
            }
        }
    }
}

static void eval_heads_from_vec(
    const LoomModel *m, const int32_t *vec_q12, LoomClassResult *out, uint32_t sat_cnt
) {
    int d = (int)m->hdr.d_model;
    memset(out, 0, sizeof(*out));
    out->sat_clamp_count = sat_cnt;

    for (uint16_t hi = 0; hi < m->hdr.n_out_heads; hi++) {
        int od = (int)m->hdr.out_dims[hi];
        const int16_t *hw = m->head_w[hi];
        const int32_t *hb = m->head_b[hi];
        int32_t best1 = -2147483647, best2 = -2147483647;
        uint16_t best_id = 0;
        for (int c = 0; c < od; c++) {
            int64_t acc = (int64_t)hb[c];
            const int16_t *row = hw + c * d;
            for (int i = 0; i < d; i++) {
                acc += ((int64_t)vec_q12[i] * (int64_t)row[i]) >> 12;
            }
            int32_t val = (int32_t)acc;
            out->logits[hi][c] = val;
            if (val > best1) {
                best2 = best1;
                best1 = val;
                best_id = (uint16_t)c;
            } else if (val > best2) {
                best2 = val;
            }
        }
        out->pred_class[hi] = best_id;
        out->top1_logit[hi] = best1;
        out->top2_logit[hi] = (od > 1) ? best2 : best1;
        out->margin_q12[hi] = (od > 1) ? (best1 - best2) : 0;
    }
}

/* -------------------- Public Task Entry Points -------------------- */

LoomStatus loom_infer_tokens_classify(
    const LoomModel *m, LoomWorkspace *ws,
    const uint16_t *tokens, uint16_t seq_len,
    LoomExecMode exec_mode, LoomClassResult *out
) {
    if (!m || !ws || !tokens || !out) return LOOM_ERR_NULL_ARG;
    if (m->hdr.flags & LOOM_FLAG_HAS_INPUT_STEM) return LOOM_ERR_BAD_TASK;
    if (seq_len == 0 || seq_len > m->hdr.max_ctx) return LOOM_ERR_SEQ_LEN;

    int d = (int)m->hdr.d_model;
    ws->sat_clamp_count = 0;
    ensure_rope_tables(m, ws);

    for (int t = 0; t < (int)seq_len; t++) {
        uint16_t tid = tokens[t];
        if (tid >= m->hdr.vocab_size) return LOOM_ERR_IN_RANGE;
        const int16_t *emb = m->token_emb + (size_t)tid * (size_t)d;
        int32_t *dst = ws->hidden + t * d;
        for (int i = 0; i < d; i++) dst[i] = (int32_t)emb[i];
    }

    run_transformer_layers(m, ws, seq_len, exec_mode);

    /* Mean-pool across sequence positions, then final RMSNorm */
    for (int i = 0; i < d; i++) {
        int64_t sum = 0;
        for (int t = 0; t < (int)seq_len; t++) sum += (int64_t)ws->hidden[t * d + i];
        ws->pooled[i] = (int32_t)(sum / (int64_t)seq_len);
    }
    rmsnorm_q12(ws->pooled, m->final_norm, ws->xn, d);
    eval_heads_from_vec(m, ws->xn, out, ws->sat_clamp_count);
    return LOOM_OK;
}

static LoomStatus embed_continuous_series(
    const LoomModel *m, LoomWorkspace *ws,
    const int32_t *series_q12, uint16_t seq_len,
    int32_t *normed_out /* optional [seq_len * in_dim] Q12 */
) {
    int d = (int)m->hdr.d_model;
    int c_in = (int)m->hdr.in_dim;
    const int32_t MAX_ABS_RAW = 1000 * 4096; /* Sanity bound for corrupted sensor frames */

    for (int t = 0; t < (int)seq_len; t++) {
        int32_t x_norm[LOOM_MAX_IN_DIM];
        for (int c = 0; c < c_in; c++) {
            int32_t raw = series_q12[t * c_in + c];
            if (raw > MAX_ABS_RAW || raw < -MAX_ABS_RAW) return LOOM_ERR_IN_RANGE;
            int64_t diff = (int64_t)raw - (int64_t)m->norm_mean_q12[c];
            int64_t nv = (diff * (int64_t)m->norm_inv_std_q12[c]) >> 12;
            /* Clamp normalized sensor input to [-12, +12] std devs */
            const int64_t CLAMP = 12ll * 4096ll;
            if (nv > CLAMP) { nv = CLAMP; ws->sat_clamp_count++; }
            else if (nv < -CLAMP) { nv = -CLAMP; ws->sat_clamp_count++; }
            x_norm[c] = (int32_t)nv;
            if (normed_out) normed_out[t * c_in + c] = x_norm[c];
        }
        int32_t *dst = ws->hidden + t * d;
        for (int i = 0; i < d; i++) {
            int64_t acc = (int64_t)m->stem_b[i];
            const int16_t *wrow = m->stem_w + i * c_in;
            for (int c = 0; c < c_in; c++) {
                acc += ((int64_t)x_norm[c] * (int64_t)wrow[c]) >> 12;
            }
            dst[i] = loom_sat_q12(acc, &ws->sat_clamp_count);
        }
    }
    return LOOM_OK;
}

LoomStatus loom_infer_series_classify(
    const LoomModel *m, LoomWorkspace *ws,
    const int32_t *series_q12, uint16_t seq_len,
    LoomExecMode exec_mode, LoomClassResult *out
) {
    if (!m || !ws || !series_q12 || !out) return LOOM_ERR_NULL_ARG;
    if (!(m->hdr.flags & LOOM_FLAG_HAS_INPUT_STEM)) return LOOM_ERR_BAD_TASK;
    if (seq_len == 0 || seq_len > m->hdr.max_ctx) return LOOM_ERR_SEQ_LEN;

    int d = (int)m->hdr.d_model;
    ws->sat_clamp_count = 0;
    ensure_rope_tables(m, ws);

    LoomStatus st = embed_continuous_series(m, ws, series_q12, seq_len, NULL);
    if (st != LOOM_OK) return st;

    run_transformer_layers(m, ws, seq_len, exec_mode);

    for (int i = 0; i < d; i++) {
        int64_t sum = 0;
        for (int t = 0; t < (int)seq_len; t++) sum += (int64_t)ws->hidden[t * d + i];
        ws->pooled[i] = (int32_t)(sum / (int64_t)seq_len);
    }
    rmsnorm_q12(ws->pooled, m->final_norm, ws->xn, d);
    eval_heads_from_vec(m, ws->xn, out, ws->sat_clamp_count);
    return LOOM_OK;
}

LoomStatus loom_infer_series_anomaly(
    const LoomModel *m, LoomWorkspace *ws,
    const int32_t *series_q12, uint16_t seq_len,
    LoomExecMode exec_mode, LoomAnomalyResult *out
) {
    if (!m || !ws || !series_q12 || !out) return LOOM_ERR_NULL_ARG;
    if (!(m->hdr.flags & LOOM_FLAG_HAS_INPUT_STEM)) return LOOM_ERR_BAD_TASK;
    if (seq_len < 2 || seq_len > m->hdr.max_ctx) return LOOM_ERR_SEQ_LEN;
    if (m->hdr.out_dims[0] != m->hdr.in_dim) return LOOM_ERR_BAD_DIMS;

    int d = (int)m->hdr.d_model;
    int c_in = (int)m->hdr.in_dim;

    memset(out, 0, sizeof(*out));
    ws->sat_clamp_count = 0;
    ensure_rope_tables(m, ws);

    LoomStatus st = embed_continuous_series(m, ws, series_q12, seq_len, ws->normed);
    if (st != LOOM_OK) return st;

    run_transformer_layers(m, ws, seq_len, exec_mode);

    /* Next-step prediction error: hidden[t] predicts ws->normed[t+1] for t = 0..seq_len-2 */
    const int16_t *hw = m->head_w[0];
    const int32_t *hb = m->head_b[0];
    int64_t total_sq_q12 = 0;
    int32_t max_step_sq_q12 = 0;
    int count = 0;

    for (int t = 0; t < (int)seq_len - 1; t++) {
        rmsnorm_q12(ws->hidden + t * d, m->final_norm, ws->xn, d);
        int64_t step_sq_q12 = 0;
        for (int c = 0; c < c_in; c++) {
            int64_t pred = (int64_t)hb[c];
            const int16_t *row = hw + c * d;
            for (int i = 0; i < d; i++) {
                pred += ((int64_t)ws->xn[i] * (int64_t)row[i]) >> 12;
            }
            if (t == (int)seq_len - 2) {
                out->last_pred_q12[c] = (int32_t)pred;
            }
            int64_t err = pred - (int64_t)ws->normed[(t + 1) * c_in + c];
            int64_t sq_q12 = (err * err) >> 12;
            step_sq_q12 += sq_q12;
            total_sq_q12 += sq_q12;
            count++;
        }
        int32_t step_mean = (int32_t)(step_sq_q12 / (int64_t)c_in);
        if (step_mean > max_step_sq_q12) max_step_sq_q12 = step_mean;
    }

    out->mse_q12 = (count > 0) ? (int32_t)(total_sq_q12 / (int64_t)count) : 0;
    out->max_step_err_q12 = max_step_sq_q12;
    out->is_anomaly = ((uint32_t)out->mse_q12 >= m->hdr.threshold_q12);
    out->sat_clamp_count = ws->sat_clamp_count;
    return LOOM_OK;
}
