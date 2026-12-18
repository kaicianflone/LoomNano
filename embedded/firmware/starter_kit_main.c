/*
 * Copyright 2026 Kai Cianflone.
 * SPDX-License-Identifier: Apache-2.0
 *
 * LoomNano Embedded Starter Kit — RP2350 (Pimoroni Tiny 2350 Headered) Firmware.
 *
 * Build modes (-DLOOM_APP_MODE=...):
 *   1 = Example A: Offline Language-Controlled RGB Device (INT4 + INT8 + Grammar)
 *   2 = Example B: Sensor Anomaly Detector (INT4 + INT8 + EWMA/CUSUM)
 *   3 = Example C: Trainable Gesture Controller (INT4 + INT8 + Threshold Rules)
 *   4 = All-in-One Starter Demo (All 3 INT4 models + all 3 classical baselines)
 *
 * Strictly boots at stock 150 MHz (1.10 V). Zero dynamic allocation in inference.
 */
#include <ctype.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "board_tiny2350.h"
#include "classical_baselines.h"
#include "sensor_source.h"
#include "../runtime/loom_embedded.h"
#include "../runtime/loom_verify_adapter.h"

#ifndef LOOM_APP_MODE
#define LOOM_APP_MODE 4
#endif

#if (LOOM_APP_MODE == 1)
#define APP_BUILD_ID "LOOM_KIT_RGB_V1"
#include "../examples/rgb_commands/firmware/weights_rgb_int4.h"
#include "../examples/rgb_commands/firmware/weights_rgb_int8.h"
#define HAS_RGB_INT4 1
#define HAS_RGB_INT8 1
#elif (LOOM_APP_MODE == 2)
#define APP_BUILD_ID "LOOM_KIT_ANOMALY_V1"
#include "../examples/sensor_anomaly/firmware/weights_anomaly_int4.h"
#include "../examples/sensor_anomaly/firmware/weights_anomaly_int8.h"
#define HAS_ANOM_INT4 1
#define HAS_ANOM_INT8 1
#elif (LOOM_APP_MODE == 3)
#define APP_BUILD_ID "LOOM_KIT_GESTURE_V1"
#include "../examples/gesture_controller/firmware/weights_gesture_int4.h"
#include "../examples/gesture_controller/firmware/weights_gesture_int8.h"
#define HAS_GEST_INT4 1
#define HAS_GEST_INT8 1
#else
#define APP_BUILD_ID "LOOM_KIT_DEMO_ALL_V1"
#include "../examples/rgb_commands/firmware/weights_rgb_int4.h"
#include "../examples/sensor_anomaly/firmware/weights_anomaly_int4.h"
#include "../examples/gesture_controller/firmware/weights_gesture_int4.h"
#define HAS_RGB_INT4  1
#define HAS_ANOM_INT4 1
#define HAS_GEST_INT4 1
#endif

#ifndef HAS_RGB_INT4
#define HAS_RGB_INT4 0
#endif
#ifndef HAS_RGB_INT8
#define HAS_RGB_INT8 0
#endif
#ifndef HAS_ANOM_INT4
#define HAS_ANOM_INT4 0
#endif
#ifndef HAS_ANOM_INT8
#define HAS_ANOM_INT8 0
#endif
#ifndef HAS_GEST_INT4
#define HAS_GEST_INT4 0
#endif
#ifndef HAS_GEST_INT8
#define HAS_GEST_INT8 0
#endif

/* Single shared static workspace & result structs across all models (zero malloc, tiny stack) */
static LoomWorkspace g_ws;
static LoomClassResult g_cls_res;
static LoomAnomalyResult g_anom_res;
static SensorBusStatus g_bus;

#if HAS_RGB_INT4
static LoomModel g_m_rgb_i4;
#endif
#if HAS_RGB_INT8
static LoomModel g_m_rgb_i8;
#endif
#if HAS_ANOM_INT4
static LoomModel g_m_anom_i4;
#endif
#if HAS_ANOM_INT8
static LoomModel g_m_anom_i8;
#endif
#if HAS_GEST_INT4
static LoomModel g_m_gest_i4;
#endif
#if HAS_GEST_INT8
static LoomModel g_m_gest_i8;
#endif

/* -------------------- Onboard RGB LED State & Safe Bounded Actuator -------------------- */

static const uint8_t COLOR_TABLE[12][3] = {
    {255, 0,   0},   /* red */
    {0,   255, 0},   /* green */
    {0,   0,   255}, /* blue */
    {255, 255, 255}, /* white */
    {255, 196, 120}, /* warm_white */
    {205, 232, 255}, /* cool_white */
    {0,   180, 160}, /* teal */
    {0,   235, 255}, /* cyan */
    {170, 0,   255}, /* purple */
    {255, 145, 0},   /* amber */
    {255, 80,  0},   /* orange */
    {255, 60,  150}, /* pink */
};

static const char *INTENT_NAMES[6] = {"POWER_OFF", "POWER_ON", "SET_COLOR", "SET_BRIGHTNESS", "SET_MODE", "UNKNOWN"};
static const char *COLOR_NAMES[12] = {"red", "green", "blue", "white", "warm_white", "cool_white", "teal", "cyan", "purple", "amber", "orange", "pink"};
static const char *MODE_NAMES[5]   = {"solid", "breathe", "pulse", "rainbow", "candle"};
#if HAS_GEST_INT4 || HAS_GEST_INT8
static const char *GEST_NAMES[5]   = {"NO_GESTURE", "SHAKE", "DOUBLE_TAP", "TILT_LEFT", "TILT_RIGHT"};
#endif

typedef struct {
    bool power_on;
    uint8_t r, g, b;
    uint8_t brightness; /* 0..100 */
    uint8_t mode;       /* 0..4 */
    uint32_t out_of_range_rejects;
} LedState;

static LedState g_led = {true, 0, 180, 160, 40, 0, 0};

static void led_apply_now(void) {
    if (!g_led.power_on || g_led.brightness == 0) {
        board_rgb_set(0, 0, 0, 0);
        return;
    }
    board_rgb_set(g_led.r, g_led.g, g_led.b, g_led.brightness);
}

static void led_tick_animation(void) {
    if (!g_led.power_on || g_led.mode == 0) return;
    uint32_t ms = to_ms_since_boot(get_absolute_time());
    if (g_led.mode == 1) { /* breathe */
        float phase = (float)(ms % 3000u) / 3000.0f;
        float s = 0.5f - 0.5f * cosf(phase * 6.2831853f);
        uint8_t eff = (uint8_t)((float)g_led.brightness * (0.15f + 0.85f * s));
        board_rgb_set(g_led.r, g_led.g, g_led.b, eff);
    } else if (g_led.mode == 2) { /* pulse */
        uint32_t ph = ms % 1000u;
        uint8_t eff = (ph < 150u || (ph > 250u && ph < 380u)) ? g_led.brightness : (uint8_t)(g_led.brightness / 6u);
        board_rgb_set(g_led.r, g_led.g, g_led.b, eff);
    } else if (g_led.mode == 3) { /* rainbow */
        uint32_t h = (ms / 15u) % 360u;
        uint8_t r = 0, g = 0, b = 0;
        uint8_t x = (uint8_t)(((h % 60u) * 255u) / 60u);
        if (h < 60u)       { r = 255; g = x; b = 0; }
        else if (h < 120u) { r = (uint8_t)(255 - x); g = 255; b = 0; }
        else if (h < 180u) { r = 0; g = 255; b = x; }
        else if (h < 240u) { r = 0; g = (uint8_t)(255 - x); b = 255; }
        else if (h < 300u) { r = x; g = 0; b = 255; }
        else               { r = 255; g = 0; b = (uint8_t)(255 - x); }
        board_rgb_set(r, g, b, g_led.brightness);
    } else if (g_led.mode == 4) { /* candle */
        uint32_t fl = ((ms * 1103515245u + 12345u) >> 16) & 31u;
        uint8_t eff = (uint8_t)((g_led.brightness * (70u + fl)) / 100u);
        board_rgb_set(255, 130, 20, eff);
    }
}

/* Firmware-side independent schema & bounds gate: never trusts raw model output blindly. */
static bool apply_validated_rgb_command(int intent, int color, int bright_bin, int mode) {
    if (intent < 0 || intent >= 6) { g_led.out_of_range_rejects++; return false; }
    if (intent == 5) return false; /* UNKNOWN -> abstain, do not mutate LED */
    if (intent == 0) {
        g_led.power_on = false;
        led_apply_now();
        return true;
    }
    if (intent == 1) {
        g_led.power_on = true;
        if (g_led.brightness == 0) g_led.brightness = 50;
        led_apply_now();
        return true;
    }
    if (intent == 2) {
        if (color < 0 || color >= 12) { g_led.out_of_range_rejects++; return false; }
        g_led.power_on = true;
        g_led.r = COLOR_TABLE[color][0];
        g_led.g = COLOR_TABLE[color][1];
        g_led.b = COLOR_TABLE[color][2];
        led_apply_now();
        return true;
    }
    if (intent == 3) {
        if (bright_bin < 0 || bright_bin > 10) { g_led.out_of_range_rejects++; return false; }
        g_led.brightness = (uint8_t)(bright_bin * 10);
        g_led.power_on = (g_led.brightness > 0);
        led_apply_now();
        return true;
    }
    if (intent == 4) {
        if (mode < 0 || mode >= 5) { g_led.out_of_range_rejects++; return false; }
        g_led.power_on = true;
        g_led.mode = (uint8_t)mode;
        led_apply_now();
        return true;
    }
    return false;
}

/* -------------------- RGB Tokenizer (exact match to rgb_task.py) -------------------- */

static const char RGB_ALPHABET[] = "abcdefghijklmnopqrstuvwxyz0123456789 %-.?!'/,:" ;

static uint16_t tokenize_rgb_cmd(const char *text, uint16_t *out, uint16_t max_len) {
    while (*text == ' ' || *text == '\t') text++;
    size_t len = strlen(text);
    while (len > 0 && (text[len - 1] == ' ' || text[len - 1] == '\t' || text[len - 1] == '\r' || text[len - 1] == '\n')) len--;
    if (len == 0) { out[0] = 1; return 1; }
    if (len > max_len) len = max_len;
    for (size_t i = 0; i < len; i++) {
        char c = (char)tolower((unsigned char)text[i]);
        const char *hit = strchr(RGB_ALPHABET, c);
        out[i] = hit ? (uint16_t)(2 + (hit - RGB_ALPHABET)) : 1u;
    }
    return (uint16_t)len;
}

/* -------------------- Latency Sorting & Percentile Helper -------------------- */

static int cmp_u32(const void *a, const void *b) {
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va > vb) - (va < vb);
}

static uint32_t g_lat_buf[512];

static void print_bench_json(const char *tag, const char *model, int exec_mode, int iters,
                             uint64_t total_us, uint32_t crc, uint32_t sat_total, uint32_t errors) {
    int n_rec = (iters < 512) ? iters : 512;
    qsort(g_lat_buf, (size_t)n_rec, sizeof(uint32_t), cmp_u32);
    uint32_t p50 = g_lat_buf[n_rec / 2];
    uint32_t p95 = g_lat_buf[(n_rec * 95) / 100];
    uint32_t p99 = g_lat_buf[(n_rec * 99) / 100];
    uint32_t pmax = g_lat_buf[n_rec - 1];
    double mean_us = (double)total_us / (double)(iters > 0 ? iters : 1);
    double dec_s = (total_us > 0) ? ((double)iters * 1e6 / (double)total_us) : 0.0;
    printf("BENCH %s {\"build_id\":\"%s\",\"model\":\"%s\",\"exec_mode\":%d,\"iters\":%d,"
           "\"total_us\":%llu,\"mean_us\":%.2f,\"p50_us\":%lu,\"p95_us\":%lu,\"p99_us\":%lu,\"max_us\":%lu,"
           "\"decisions_per_s\":%.2f,\"crc32\":\"0x%08lx\",\"sat_clamps\":%lu,\"errors\":%lu,"
           "\"fc0_khz\":%lu,\"die_temp_c\":%.2f,\"stack_peak_b\":%lu}\n",
           tag, APP_BUILD_ID, model, exec_mode, iters,
           (unsigned long long)total_us, mean_us,
           (unsigned long)p50, (unsigned long)p95, (unsigned long)p99, (unsigned long)pmax,
           dec_s, (unsigned long)crc, (unsigned long)sat_total, (unsigned long)errors,
           (unsigned long)frequency_count_khz(CLOCKS_FC0_SRC_VALUE_CLK_SYS),
           (double)board_read_die_temp_c(),
           (unsigned long)board_stack_peak_bytes());
}

static uint32_t crc32_step(uint32_t c, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        c ^= p[i];
        for (int b = 0; b < 8; b++) c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
    }
    return c;
}

/* -------------------- Example A Handlers -------------------- */
#if HAS_RGB_INT4 || HAS_RGB_INT8
static const char *BUILTIN_RGB_PROMPTS[10] = {
    "turn the light teal",
    "dim to 20 percent",
    "make it warm white",
    "turn off the light",
    "start breathe mode",
    "turn on the light",
    "set color to crimson",
    "set brightness to 80%",
    "switch to rainbow",
    "set brightness to 150 percent",
};

static const LoomModel *select_rgb_model(const char *mname) {
#if HAS_RGB_INT4
    if (strcmp(mname, "int4") == 0) return &g_m_rgb_i4;
#endif
#if HAS_RGB_INT8
    if (strcmp(mname, "int8") == 0) return &g_m_rgb_i8;
#endif
    return NULL;
}

static void handle_rgb_eval(const char *mname, int exec_mode, const char *cmd_text, bool apply_led) {
    uint64_t t_e2e0 = time_us_64();
    int pi = 5, pc = 0, pb = 0, pm = 0;
    int32_t margin = 0;
    uint32_t sat = 0;
    uint64_t k_us = 0;
    uint16_t ntok = 0;

    if (strcmp(mname, "grammar") == 0) {
        uint64_t t0 = time_us_64();
        RgbCmdDecision d = baseline_rgb_grammar(cmd_text);
        k_us = time_us_64() - t0;
        pi = d.intent; pc = d.color; pb = d.brightness; pm = d.mode;
        ntok = (uint16_t)strlen(cmd_text);
    } else {
        const LoomModel *m = select_rgb_model(mname);
        if (!m) { printf("ERR_MODEL %s\n", mname); return; }
        static uint16_t toks[48];
        ntok = tokenize_rgb_cmd(cmd_text, toks, 48);
        uint64_t t0 = time_us_64();
        LoomStatus st = loom_infer_tokens_classify(m, &g_ws, toks, ntok, (LoomExecMode)exec_mode, &g_cls_res);
        k_us = time_us_64() - t0;
        if (st != LOOM_OK) { printf("ERR_INFER %d\n", (int)st); return; }
        pi = (int)g_cls_res.pred_class[0];
        pc = (int)g_cls_res.pred_class[1];
        pb = (int)g_cls_res.pred_class[2];
        pm = (int)g_cls_res.pred_class[3];
        margin = g_cls_res.margin_q12[0];
        sat = g_cls_res.sat_clamp_count;
        if (pi != 5 && margin < (int32_t)m->hdr.threshold_q12) {
            pi = 5; /* Abstain on low confidence */
        }
    }

    bool applied = false;
    if (apply_led) {
        applied = apply_validated_rgb_command(pi, pc, pb, pm);
    }
    uint64_t e2e_us = time_us_64() - t_e2e0;
    printf("RGB_OUT {\"model\":\"%s\",\"exec\":%d,\"tokens\":%u,\"intent\":%d,\"intent_name\":\"%s\","
           "\"color\":%d,\"color_name\":\"%s\",\"brightness\":%d,\"mode\":%d,\"mode_name\":\"%s\","
           "\"margin_q12\":%ld,\"applied\":%s,\"kernel_us\":%llu,\"e2e_us\":%llu,\"sat\":%lu}\n",
           mname, exec_mode, (unsigned)ntok, pi, INTENT_NAMES[pi],
           pc, COLOR_NAMES[pc], pb * 10, pm, MODE_NAMES[pm],
           (long)margin, applied ? "true" : "false",
           (unsigned long long)k_us, (unsigned long long)e2e_us, (unsigned long)sat);
}

static void handle_rgb_bench(const char *mname, int exec_mode, int iters) {
    if (iters < 1) iters = 100;
    const LoomModel *m = (strcmp(mname, "grammar") == 0) ? NULL : select_rgb_model(mname);
    if (strcmp(mname, "grammar") != 0 && !m) { printf("ERR_MODEL %s\n", mname); return; }

    /* Pre-tokenize outside kernel timer (static to keep Core 0 stack tiny) */
    static uint16_t ptoks[10][48];
    static uint16_t plens[10];
    for (int i = 0; i < 10; i++) plens[i] = tokenize_rgb_cmd(BUILTIN_RGB_PROMPTS[i], ptoks[i], 48);

    /* Warmup */
    for (int w = 0; w < 5; w++) {
        if (m) { loom_infer_tokens_classify(m, &g_ws, ptoks[0], plens[0], (LoomExecMode)exec_mode, &g_cls_res); }
        else { (void)baseline_rgb_grammar(BUILTIN_RGB_PROMPTS[0]); }
    }

    uint64_t total_us = 0;
    uint32_t crc = 0xFFFFFFFFu, sat_tot = 0, errs = 0;
    for (int it = 0; it < iters; it++) {
        int idx = it % 10;
        uint8_t rec[4] = {5, 0, 0, 0};
        uint64_t t0 = time_us_64();
        if (m) {
            LoomStatus st = loom_infer_tokens_classify(m, &g_ws, ptoks[idx], plens[idx], (LoomExecMode)exec_mode, &g_cls_res);
            if (st != LOOM_OK) { errs++; }
            else {
                int pi = (int)g_cls_res.pred_class[0];
                if (pi != 5 && g_cls_res.margin_q12[0] < (int32_t)m->hdr.threshold_q12) pi = 5;
                rec[0] = (uint8_t)pi; rec[1] = (uint8_t)g_cls_res.pred_class[1];
                rec[2] = (uint8_t)g_cls_res.pred_class[2]; rec[3] = (uint8_t)g_cls_res.pred_class[3];
                sat_tot += g_cls_res.sat_clamp_count;
            }
        } else {
            RgbCmdDecision d = baseline_rgb_grammar(BUILTIN_RGB_PROMPTS[idx]);
            rec[0] = (uint8_t)d.intent; rec[1] = (uint8_t)d.color;
            rec[2] = (uint8_t)d.brightness; rec[3] = (uint8_t)d.mode;
        }
        uint32_t dt = (uint32_t)(time_us_64() - t0);
        total_us += dt;
        if (it < 512) g_lat_buf[it] = dt;
        crc = crc32_step(crc, rec, 4);
    }
    print_bench_json("RGB", mname, exec_mode, iters, total_us, ~crc, sat_tot, errs);
}

static void handle_rgb_stress(const char *mname, int exec_mode, int dur_s) {
    const LoomModel *m = select_rgb_model(mname);
    if (!m) { printf("ERR_MODEL %s\n", mname); return; }
    static uint16_t ptoks[10][48];
    static uint16_t plens[10];
    for (int i = 0; i < 10; i++) plens[i] = tokenize_rgb_cmd(BUILTIN_RGB_PROMPTS[i], ptoks[i], 48);

    uint64_t target_us = (uint64_t)dur_s * 1000000ull;
    uint64_t t_start = time_us_64();
    float temp0 = board_read_die_temp_c();
    uint32_t ref_crc = 0, crc_mm = 0, errs = 0, sat_tot = 0, reqs = 0, cycles = 0, deadline_miss = 0;

    while ((time_us_64() - t_start) < target_us) {
        uint32_t c = 0xFFFFFFFFu;
        for (int i = 0; i < 10; i++) {
            uint64_t t0 = time_us_64();
            LoomStatus st = loom_infer_tokens_classify(m, &g_ws, ptoks[i], plens[i], (LoomExecMode)exec_mode, &g_cls_res);
            uint64_t dt = time_us_64() - t0;
            if (dt > 250000ull) deadline_miss++;
            if (st != LOOM_OK) { errs++; continue; }
            sat_tot += g_cls_res.sat_clamp_count;
            uint8_t rec[4] = {(uint8_t)g_cls_res.pred_class[0], (uint8_t)g_cls_res.pred_class[1], (uint8_t)g_cls_res.pred_class[2], (uint8_t)g_cls_res.pred_class[3]};
            c = crc32_step(c, rec, 4);
            reqs++;
        }
        uint32_t cycle_crc = ~c;
        if (cycles == 0) ref_crc = cycle_crc;
        else if (cycle_crc != ref_crc) crc_mm++;
        cycles++;
    }
    uint64_t wall_us = time_us_64() - t_start;
    printf("STRESS RGB {\"build_id\":\"%s\",\"model\":\"%s\",\"exec_mode\":%d,\"duration_s\":%.2f,"
           "\"requests\":%lu,\"cycles\":%lu,\"ref_crc32\":\"0x%08lx\",\"crc_mismatches\":%lu,"
           "\"errors\":%lu,\"deadline_misses_250ms\":%lu,\"sat_clamps\":%lu,"
           "\"fc0_khz\":%lu,\"temp_start_c\":%.2f,\"temp_end_c\":%.2f,\"stack_peak_b\":%lu}\n",
           APP_BUILD_ID, mname, exec_mode, (double)wall_us / 1e6,
           (unsigned long)reqs, (unsigned long)cycles, (unsigned long)ref_crc,
           (unsigned long)crc_mm, (unsigned long)errs, (unsigned long)deadline_miss,
           (unsigned long)sat_tot,
           (unsigned long)frequency_count_khz(CLOCKS_FC0_SRC_VALUE_CLK_SYS),
           (double)temp0, (double)board_read_die_temp_c(),
           (unsigned long)board_stack_peak_bytes());
}
#endif

/* -------------------- Sensor Replay Parser & Example B / C Handlers -------------------- */

#if HAS_ANOM_INT4 || HAS_ANOM_INT8 || HAS_GEST_INT4 || HAS_GEST_INT8
static int parse_q12_series(const char *s, int32_t *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) return -1;
        out[n++] = (int32_t)v;
        p = end;
    }
    return n;
}

static void synth_bench_window(int kind, int32_t out_q12[96]) {
    for (int t = 0; t < 32; t++) {
        float tf = (float)t / 50.0f;
        float x = 0.25f * sinf(6.283185f * 3.0f * tf);
        float y = 0.20f * cosf(6.283185f * 3.0f * tf);
        float z = 1.0f + 0.10f * sinf(6.283185f * 3.0f * tf + 1.2f);
        if (kind == 1 && (t == 10 || t == 22)) z += 1.5f;
        else if (kind == 2) { x += 0.04f * (float)t; y -= 0.03f * (float)t; }
        else if (kind == 3) { x = 0.0f; y = 0.0f; z = 1.0f; }
        else if (kind == 4) { x = 1.1f * sinf(6.283185f * 6.0f * tf); }
        out_q12[t * 3 + 0] = (int32_t)lrintf(x * 4096.0f);
        out_q12[t * 3 + 1] = (int32_t)lrintf(y * 4096.0f);
        out_q12[t * 3 + 2] = (int32_t)lrintf(z * 4096.0f);
    }
}
#endif

#if HAS_ANOM_INT4 || HAS_ANOM_INT8
static const LoomModel *select_anom_model(const char *mname) {
#if HAS_ANOM_INT4
    if (strcmp(mname, "int4") == 0) return &g_m_anom_i4;
#endif
#if HAS_ANOM_INT8
    if (strcmp(mname, "int8") == 0) return &g_m_anom_i8;
#endif
    return NULL;
}

static void handle_anom_replay(const char *mname, int exec_mode, const char *csv) {
    uint64_t t_e2e0 = time_us_64();
    static int32_t win[96];
    int n = parse_q12_series(csv, win, 96);
    if (n != 96) { printf("ERR_LEN %d\n", n); return; }

    if (strcmp(mname, "ewma") == 0) {
        const LoomModel *ref = select_anom_model("int4");
        uint64_t t0 = time_us_64();
        int32_t sc = baseline_anomaly_ewma_cusum_q12(win, 32, ref->norm_mean_q12, ref->norm_inv_std_q12);
        uint64_t k_us = time_us_64() - t0;
        bool is_an = (sc > 6000);
        board_rgb_set(is_an ? 255 : 0, is_an ? 0 : 255, 0, 40);
        uint64_t e2e_us = time_us_64() - t_e2e0;
        printf("ANOM_OUT {\"model\":\"ewma\",\"exec\":%d,\"score_q12\":%ld,\"is_anomaly\":%s,\"kernel_us\":%llu,\"e2e_us\":%llu}\n",
               exec_mode, (long)sc, is_an ? "true" : "false", (unsigned long long)k_us, (unsigned long long)e2e_us);
        return;
    }

    const LoomModel *m = select_anom_model(mname);
    if (!m) { printf("ERR_MODEL %s\n", mname); return; }
    uint64_t t0 = time_us_64();
    LoomStatus st = loom_infer_series_anomaly(m, &g_ws, win, 32, (LoomExecMode)exec_mode, &g_anom_res);
    uint64_t k_us = time_us_64() - t0;
    if (st != LOOM_OK) { printf("ERR_INFER %d\n", (int)st); return; }
    if (g_anom_res.is_anomaly) board_rgb_set(255, 0, 0, 50);
    else if ((uint32_t)g_anom_res.mse_q12 >= (m->hdr.threshold_q12 * 3u) / 4u) board_rgb_set(255, 145, 0, 40);
    else board_rgb_set(0, 220, 60, 30);
    uint64_t e2e_us = time_us_64() - t_e2e0;
    printf("ANOM_OUT {\"model\":\"%s\",\"exec\":%d,\"mse_q12\":%ld,\"max_step_q12\":%ld,"
           "\"threshold_q12\":%lu,\"is_anomaly\":%s,\"kernel_us\":%llu,\"e2e_us\":%llu,\"sat\":%lu}\n",
           mname, exec_mode, (long)g_anom_res.mse_q12, (long)g_anom_res.max_step_err_q12,
           (unsigned long)m->hdr.threshold_q12, g_anom_res.is_anomaly ? "true" : "false",
           (unsigned long long)k_us, (unsigned long long)e2e_us, (unsigned long)g_anom_res.sat_clamp_count);
}

static void handle_anom_bench(const char *mname, int exec_mode, int iters) {
    if (iters < 1) iters = 100;
    const LoomModel *m = (strcmp(mname, "ewma") == 0) ? NULL : select_anom_model(mname);
    const LoomModel *ref = select_anom_model("int4");
    if (strcmp(mname, "ewma") != 0 && !m) { printf("ERR_MODEL %s\n", mname); return; }

    static int32_t wins[4][96];
    for (int k = 0; k < 4; k++) synth_bench_window(k, wins[k]);
    for (int w = 0; w < 3; w++) {
        if (m) { loom_infer_series_anomaly(m, &g_ws, wins[0], 32, (LoomExecMode)exec_mode, &g_anom_res); }
    }
    uint64_t total_us = 0;
    uint32_t crc = 0xFFFFFFFFu, sat_tot = 0, errs = 0;
    for (int it = 0; it < iters; it++) {
        int idx = it & 3;
        int32_t val = 0;
        uint64_t t0 = time_us_64();
        if (m) {
            LoomStatus st = loom_infer_series_anomaly(m, &g_ws, wins[idx], 32, (LoomExecMode)exec_mode, &g_anom_res);
            if (st != LOOM_OK) errs++;
            else { val = g_anom_res.mse_q12; sat_tot += g_anom_res.sat_clamp_count; }
        } else {
            val = baseline_anomaly_ewma_cusum_q12(wins[idx], 32, ref->norm_mean_q12, ref->norm_inv_std_q12);
        }
        uint32_t dt = (uint32_t)(time_us_64() - t0);
        total_us += dt;
        if (it < 512) g_lat_buf[it] = dt;
        crc = crc32_step(crc, &val, sizeof(val));
    }
    print_bench_json("ANOM", mname, exec_mode, iters, total_us, ~crc, sat_tot, errs);
}

static void handle_anom_stress(const char *mname, int exec_mode, int dur_s) {
    const LoomModel *m = select_anom_model(mname);
    if (!m) { printf("ERR_MODEL %s\n", mname); return; }
    static int32_t wins[4][96];
    for (int k = 0; k < 4; k++) synth_bench_window(k, wins[k]);
    uint64_t target_us = (uint64_t)dur_s * 1000000ull;
    uint64_t t_start = time_us_64();
    float temp0 = board_read_die_temp_c();
    uint32_t ref_crc = 0, crc_mm = 0, errs = 0, sat_tot = 0, reqs = 0, cycles = 0, deadline_miss = 0;
    while ((time_us_64() - t_start) < target_us) {
        uint32_t c = 0xFFFFFFFFu;
        for (int k = 0; k < 4; k++) {
            uint64_t t0 = time_us_64();
            LoomStatus st = loom_infer_series_anomaly(m, &g_ws, wins[k], 32, (LoomExecMode)exec_mode, &g_anom_res);
            uint64_t dt = time_us_64() - t0;
            if (dt > 160000ull) deadline_miss++; /* stride = 160 ms @ 50 Hz */
            if (st != LOOM_OK) { errs++; continue; }
            sat_tot += g_anom_res.sat_clamp_count;
            c = crc32_step(c, &g_anom_res.mse_q12, sizeof(g_anom_res.mse_q12));
            reqs++;
        }
        uint32_t cc = ~c;
        if (cycles == 0) ref_crc = cc;
        else if (cc != ref_crc) crc_mm++;
        cycles++;
    }
    uint64_t wall_us = time_us_64() - t_start;
    printf("STRESS ANOM {\"build_id\":\"%s\",\"model\":\"%s\",\"exec_mode\":%d,\"duration_s\":%.2f,"
           "\"requests\":%lu,\"cycles\":%lu,\"ref_crc32\":\"0x%08lx\",\"crc_mismatches\":%lu,"
           "\"errors\":%lu,\"deadline_misses_160ms\":%lu,\"sat_clamps\":%lu,"
           "\"fc0_khz\":%lu,\"temp_start_c\":%.2f,\"temp_end_c\":%.2f,\"stack_peak_b\":%lu}\n",
           APP_BUILD_ID, mname, exec_mode, (double)wall_us / 1e6,
           (unsigned long)reqs, (unsigned long)cycles, (unsigned long)ref_crc,
           (unsigned long)crc_mm, (unsigned long)errs, (unsigned long)deadline_miss,
           (unsigned long)sat_tot,
           (unsigned long)frequency_count_khz(CLOCKS_FC0_SRC_VALUE_CLK_SYS),
           (double)temp0, (double)board_read_die_temp_c(),
           (unsigned long)board_stack_peak_bytes());
}
#endif

#if HAS_GEST_INT4 || HAS_GEST_INT8
static const LoomModel *select_gest_model(const char *mname) {
#if HAS_GEST_INT4
    if (strcmp(mname, "int4") == 0) return &g_m_gest_i4;
#endif
#if HAS_GEST_INT8
    if (strcmp(mname, "int8") == 0) return &g_m_gest_i8;
#endif
    return NULL;
}

static void gesture_led_feedback(int pred) {
    static const uint8_t GCOL[5][3] = {
        {0, 120, 40},   /* NO_GESTURE: dim green */
        {170, 0, 255},  /* SHAKE: purple */
        {0, 235, 255},  /* DOUBLE_TAP: cyan */
        {255, 145, 0},  /* TILT_LEFT: amber */
        {0, 80, 255},   /* TILT_RIGHT: blue */
    };
    if (pred < 0 || pred >= 5) pred = 0;
    board_rgb_set(GCOL[pred][0], GCOL[pred][1], GCOL[pred][2], pred == 0 ? 15 : 50);
}

static void handle_gest_replay(const char *mname, int exec_mode, const char *csv) {
    uint64_t t_e2e0 = time_us_64();
    static int32_t win[96];
    int n = parse_q12_series(csv, win, 96);
    if (n != 96) { printf("ERR_LEN %d\n", n); return; }

    int pred = 0;
    int32_t margin = 0;
    uint32_t sat = 0;
    uint64_t k_us = 0;

    if (strcmp(mname, "rules") == 0) {
        uint64_t t0 = time_us_64();
        pred = baseline_gesture_rules(win, 32);
        k_us = time_us_64() - t0;
    } else {
        const LoomModel *m = select_gest_model(mname);
        if (!m) { printf("ERR_MODEL %s\n", mname); return; }
        uint64_t t0 = time_us_64();
        LoomStatus st = loom_infer_series_classify(m, &g_ws, win, 32, (LoomExecMode)exec_mode, &g_cls_res);
        k_us = time_us_64() - t0;
        if (st != LOOM_OK) { printf("ERR_INFER %d\n", (int)st); return; }
        pred = (int)g_cls_res.pred_class[0];
        margin = g_cls_res.margin_q12[0];
        sat = g_cls_res.sat_clamp_count;
        if (pred != 0 && margin < (int32_t)m->hdr.threshold_q12) pred = 0;
    }
    gesture_led_feedback(pred);
    uint64_t e2e_us = time_us_64() - t_e2e0;
    printf("GEST_OUT {\"model\":\"%s\",\"exec\":%d,\"pred\":%d,\"label\":\"%s\","
           "\"margin_q12\":%ld,\"kernel_us\":%llu,\"e2e_us\":%llu,\"sat\":%lu}\n",
           mname, exec_mode, pred, GEST_NAMES[pred], (long)margin,
           (unsigned long long)k_us, (unsigned long long)e2e_us, (unsigned long)sat);
}

static void handle_gest_bench(const char *mname, int exec_mode, int iters) {
    if (iters < 1) iters = 100;
    const LoomModel *m = (strcmp(mname, "rules") == 0) ? NULL : select_gest_model(mname);
    if (strcmp(mname, "rules") != 0 && !m) { printf("ERR_MODEL %s\n", mname); return; }

    static int32_t wins[5][96];
    for (int k = 0; k < 5; k++) synth_bench_window(k, wins[k]);
    for (int w = 0; w < 3; w++) {
        if (m) { loom_infer_series_classify(m, &g_ws, wins[0], 32, (LoomExecMode)exec_mode, &g_cls_res); }
    }
    uint64_t total_us = 0;
    uint32_t crc = 0xFFFFFFFFu, sat_tot = 0, errs = 0;
    for (int it = 0; it < iters; it++) {
        int idx = it % 5;
        uint8_t pred = 0;
        uint64_t t0 = time_us_64();
        if (m) {
            LoomStatus st = loom_infer_series_classify(m, &g_ws, wins[idx], 32, (LoomExecMode)exec_mode, &g_cls_res);
            if (st != LOOM_OK) errs++;
            else {
                int p = (int)g_cls_res.pred_class[0];
                if (p != 0 && g_cls_res.margin_q12[0] < (int32_t)m->hdr.threshold_q12) p = 0;
                pred = (uint8_t)p;
                sat_tot += g_cls_res.sat_clamp_count;
            }
        } else {
            pred = (uint8_t)baseline_gesture_rules(wins[idx], 32);
        }
        uint32_t dt = (uint32_t)(time_us_64() - t0);
        total_us += dt;
        if (it < 512) g_lat_buf[it] = dt;
        crc = crc32_step(crc, &pred, 1);
    }
    print_bench_json("GEST", mname, exec_mode, iters, total_us, ~crc, sat_tot, errs);
}

static void handle_gest_stress(const char *mname, int exec_mode, int dur_s) {
    const LoomModel *m = select_gest_model(mname);
    if (!m) { printf("ERR_MODEL %s\n", mname); return; }
    static int32_t wins[5][96];
    for (int k = 0; k < 5; k++) synth_bench_window(k, wins[k]);
    uint64_t target_us = (uint64_t)dur_s * 1000000ull;
    uint64_t t_start = time_us_64();
    float temp0 = board_read_die_temp_c();
    uint32_t ref_crc = 0, crc_mm = 0, errs = 0, sat_tot = 0, reqs = 0, cycles = 0, deadline_miss = 0;
    while ((time_us_64() - t_start) < target_us) {
        uint32_t c = 0xFFFFFFFFu;
        for (int k = 0; k < 5; k++) {
            uint64_t t0 = time_us_64();
            LoomStatus st = loom_infer_series_classify(m, &g_ws, wins[k], 32, (LoomExecMode)exec_mode, &g_cls_res);
            uint64_t dt = time_us_64() - t0;
            if (dt > 160000ull) deadline_miss++;
            if (st != LOOM_OK) { errs++; continue; }
            sat_tot += g_cls_res.sat_clamp_count;
            uint8_t p = (uint8_t)g_cls_res.pred_class[0];
            c = crc32_step(c, &p, 1);
            reqs++;
        }
        uint32_t cc = ~c;
        if (cycles == 0) ref_crc = cc;
        else if (cc != ref_crc) crc_mm++;
        cycles++;
    }
    uint64_t wall_us = time_us_64() - t_start;
    printf("STRESS GEST {\"build_id\":\"%s\",\"model\":\"%s\",\"exec_mode\":%d,\"duration_s\":%.2f,"
           "\"requests\":%lu,\"cycles\":%lu,\"ref_crc32\":\"0x%08lx\",\"crc_mismatches\":%lu,"
           "\"errors\":%lu,\"deadline_misses_160ms\":%lu,\"sat_clamps\":%lu,"
           "\"fc0_khz\":%lu,\"temp_start_c\":%.2f,\"temp_end_c\":%.2f,\"stack_peak_b\":%lu}\n",
           APP_BUILD_ID, mname, exec_mode, (double)wall_us / 1e6,
           (unsigned long)reqs, (unsigned long)cycles, (unsigned long)ref_crc,
           (unsigned long)crc_mm, (unsigned long)errs, (unsigned long)deadline_miss,
           (unsigned long)sat_tot,
           (unsigned long)frequency_count_khz(CLOCKS_FC0_SRC_VALUE_CLK_SYS),
           (double)temp0, (double)board_read_die_temp_c(),
           (unsigned long)board_stack_peak_bytes());
}
#endif

/* -------------------- System Info & Command Loop -------------------- */

static void cmd_id(void) {
    printf("ID {\"build_id\":\"%s\",\"app_mode\":%d,\"board\":\"pimoroni_tiny2350\","
           "\"sizeof_workspace_b\":%u,\"stack_peak_b\":%lu,\"heap_allocs\":0,"
           "\"i2c_found_count\":%u,\"imu_driver\":%d,\"imu_addr\":\"0x%02x\",\"models\":{",
           APP_BUILD_ID, (int)LOOM_APP_MODE, (unsigned)sizeof(LoomWorkspace),
           (unsigned long)board_stack_peak_bytes(), (unsigned)g_bus.found_count,
           (int)g_bus.driver, (unsigned)g_bus.i2c_addr);
    bool first = true;
#if HAS_RGB_INT4
    printf("%s\"rgb_int4\":{\"bytes\":%lu,\"params\":%lu,\"crc32\":\"0x%08lx\"}",
           first ? "" : ",", (unsigned long)g_m_rgb_i4.blob_bytes, (unsigned long)g_m_rgb_i4.hdr.param_count, (unsigned long)g_m_rgb_i4.hdr.payload_crc32);
    first = false;
#endif
#if HAS_RGB_INT8
    printf("%s\"rgb_int8\":{\"bytes\":%lu,\"params\":%lu,\"crc32\":\"0x%08lx\"}",
           first ? "" : ",", (unsigned long)g_m_rgb_i8.blob_bytes, (unsigned long)g_m_rgb_i8.hdr.param_count, (unsigned long)g_m_rgb_i8.hdr.payload_crc32);
    first = false;
#endif
#if HAS_ANOM_INT4
    printf("%s\"anom_int4\":{\"bytes\":%lu,\"params\":%lu,\"crc32\":\"0x%08lx\"}",
           first ? "" : ",", (unsigned long)g_m_anom_i4.blob_bytes, (unsigned long)g_m_anom_i4.hdr.param_count, (unsigned long)g_m_anom_i4.hdr.payload_crc32);
    first = false;
#endif
#if HAS_ANOM_INT8
    printf("%s\"anom_int8\":{\"bytes\":%lu,\"params\":%lu,\"crc32\":\"0x%08lx\"}",
           first ? "" : ",", (unsigned long)g_m_anom_i8.blob_bytes, (unsigned long)g_m_anom_i8.hdr.param_count, (unsigned long)g_m_anom_i8.hdr.payload_crc32);
    first = false;
#endif
#if HAS_GEST_INT4
    printf("%s\"gest_int4\":{\"bytes\":%lu,\"params\":%lu,\"crc32\":\"0x%08lx\"}",
           first ? "" : ",", (unsigned long)g_m_gest_i4.blob_bytes, (unsigned long)g_m_gest_i4.hdr.param_count, (unsigned long)g_m_gest_i4.hdr.payload_crc32);
    first = false;
#endif
#if HAS_GEST_INT8
    printf("%s\"gest_int8\":{\"bytes\":%lu,\"params\":%lu,\"crc32\":\"0x%08lx\"}",
           first ? "" : ",", (unsigned long)g_m_gest_i8.blob_bytes, (unsigned long)g_m_gest_i8.hdr.param_count, (unsigned long)g_m_gest_i8.hdr.payload_crc32);
#endif
    printf("}}\n");
}

static char g_line[1536];

int main(void) {
    /* Boot strictly at stock 150 MHz (1.10 V) before initializing peripherals and models. */
    stdio_init_all();
    adc_init();
    adc_set_temp_sensor_enabled(true);
    board_dwt_enable();
    board_rgb_init();
    board_rgb_set(0, 120, 80, 25); /* Boot indicator: soft teal */
    board_stack_paint();

    loom_runtime_init();
    loom_workspace_reset(&g_ws);

    /* Validate all embedded flash models with CRC-32 before accepting commands */
#if HAS_RGB_INT4
    if (loom_model_init(&g_m_rgb_i4, w_rgb_int4, w_rgb_int4_size) != LOOM_OK) board_rgb_set(255, 0, 0, 80);
#endif
#if HAS_RGB_INT8
    if (loom_model_init(&g_m_rgb_i8, w_rgb_int8, w_rgb_int8_size) != LOOM_OK) board_rgb_set(255, 0, 0, 80);
#endif
#if HAS_ANOM_INT4
    if (loom_model_init(&g_m_anom_i4, w_anomaly_int4, w_anomaly_int4_size) != LOOM_OK) board_rgb_set(255, 0, 0, 80);
#endif
#if HAS_ANOM_INT8
    if (loom_model_init(&g_m_anom_i8, w_anomaly_int8, w_anomaly_int8_size) != LOOM_OK) board_rgb_set(255, 0, 0, 80);
#endif
#if HAS_GEST_INT4
    if (loom_model_init(&g_m_gest_i4, w_gesture_int4, w_gesture_int4_size) != LOOM_OK) board_rgb_set(255, 0, 0, 80);
#endif
#if HAS_GEST_INT8
    if (loom_model_init(&g_m_gest_i8, w_gesture_int8, w_gesture_int8_size) != LOOM_OK) board_rgb_set(255, 0, 0, 80);
#endif

    loom_multicore_init();

    for (int i = 0; i < 60 && !stdio_usb_connected(); i++) sleep_ms(50);
    sleep_ms(150);
    printf("READY %s\n", APP_BUILD_ID);
    fflush(stdout);

    int lpos = 0;
    while (true) {
        int ch = getchar_timeout_us(20000);
        if (ch == PICO_ERROR_TIMEOUT) {
            led_tick_animation();
            continue;
        }
        if (ch == '\r' || ch == '\n') {
            if (lpos == 0) continue;
            g_line[lpos] = '\0';
            lpos = 0;

            char mname[16];
            int p1 = 0, p2 = 0;
            if (strcmp(g_line, "ID") == 0) {
                cmd_id();
            } else if (strcmp(g_line, "CLKINFO") == 0) {
                board_print_clkinfo("NOW");
            } else if (strcmp(g_line, "HELP") == 0) {
#if LOOM_ENABLE_EXPERIMENTAL_OC
                printf("HELP %s: ID | CLKINFO | SETCLK <150|250(OC,own-risk)> | I2C_SCAN | RGB <cmd> | RGB_EVAL | RGB_BENCH | RGB_STRESS | ANOM_REPLAY | ANOM_BENCH | ANOM_STRESS | GEST_REPLAY | GEST_BENCH | GEST_STRESS | BOOTSEL\n", APP_BUILD_ID);
#else
                printf("HELP %s: ID | CLKINFO | SETCLK 150 | I2C_SCAN | RGB <cmd> | RGB_EVAL | RGB_BENCH | RGB_STRESS | ANOM_REPLAY | ANOM_BENCH | ANOM_STRESS | GEST_REPLAY | GEST_BENCH | GEST_STRESS | BOOTSEL\n", APP_BUILD_ID);
#endif
            } else if (strcmp(g_line, "I2C_SCAN") == 0) {
                sensor_bus_init_and_scan(&g_bus);
                printf("I2C_SCAN {\"found_count\":%u,\"driver\":%d,\"addr\":\"0x%02x\",\"addrs\":[",
                       (unsigned)g_bus.found_count, (int)g_bus.driver, (unsigned)g_bus.i2c_addr);
                for (uint8_t i = 0; i < g_bus.found_count; i++) {
                    printf("%s\"0x%02x\"", i ? "," : "", (unsigned)g_bus.found_addrs[i]);
                }
                printf("]}\n");
            } else if (sscanf(g_line, "SETCLK %d", &p1) == 1) {
#if !LOOM_ENABLE_EXPERIMENTAL_OC
                if (p1 == 250) {
                    printf("SETCLK ERR_OC_DISABLED 250 (rebuild with -DLOOM_ENABLE_EXPERIMENTAL_OC=1; non-stock, own risk)\n");
                } else
#endif
                {
                    bool ok = board_set_clock_profile((uint32_t)p1);
                    board_print_clkinfo("AFTER");
                    printf("SETCLK %s %d\n", ok ? "OK" : "ERR", p1);
                }
            } else if (strcmp(g_line, "BOOTSEL") == 0 || strcmp(g_line, "bootsel") == 0) {
                printf("OK_BOOTSEL\n"); fflush(stdout); sleep_ms(100);
                reset_usb_boot(0, 0);
            }
#if HAS_RGB_INT4 || HAS_RGB_INT8
            else if (strncmp(g_line, "RGB ", 4) == 0) {
                handle_rgb_eval("int4", 2, g_line + 4, true);
            } else if (strncmp(g_line, "RGB_EVAL ", 9) == 0) {
                int nread = 0;
                if (sscanf(g_line + 9, "%15s %d %n", mname, &p1, &nread) >= 2 && nread > 0) {
                    handle_rgb_eval(mname, p1, g_line + 9 + nread, true);
                } else {
                    printf("ERR_ARG RGB_EVAL\n");
                }
            } else if (sscanf(g_line, "RGB_BENCH %15s %d %d", mname, &p1, &p2) == 3) {
                handle_rgb_bench(mname, p1, p2);
            } else if (sscanf(g_line, "RGB_STRESS %15s %d %d", mname, &p1, &p2) == 3) {
                handle_rgb_stress(mname, p1, p2);
            }
#endif
#if HAS_ANOM_INT4 || HAS_ANOM_INT8
            else if (strncmp(g_line, "ANOM_REPLAY ", 12) == 0) {
                int nread = 0;
                if (sscanf(g_line + 12, "%15s %d %n", mname, &p1, &nread) >= 2 && nread > 0) {
                    handle_anom_replay(mname, p1, g_line + 12 + nread);
                } else {
                    printf("ERR_ARG ANOM_REPLAY\n");
                }
            } else if (sscanf(g_line, "ANOM_BENCH %15s %d %d", mname, &p1, &p2) == 3) {
                handle_anom_bench(mname, p1, p2);
            } else if (sscanf(g_line, "ANOM_STRESS %15s %d %d", mname, &p1, &p2) == 3) {
                handle_anom_stress(mname, p1, p2);
            }
#endif
#if HAS_GEST_INT4 || HAS_GEST_INT8
            else if (strncmp(g_line, "GEST_REPLAY ", 12) == 0) {
                int nread = 0;
                if (sscanf(g_line + 12, "%15s %d %n", mname, &p1, &nread) >= 2 && nread > 0) {
                    handle_gest_replay(mname, p1, g_line + 12 + nread);
                } else {
                    printf("ERR_ARG GEST_REPLAY\n");
                }
            } else if (sscanf(g_line, "GEST_BENCH %15s %d %d", mname, &p1, &p2) == 3) {
                handle_gest_bench(mname, p1, p2);
            } else if (sscanf(g_line, "GEST_STRESS %15s %d %d", mname, &p1, &p2) == 3) {
                handle_gest_stress(mname, p1, p2);
            } else if (sscanf(g_line, "CAPTURE_IMU %d", &p1) == 1) {
                if (g_bus.driver == SENSOR_DRIVER_NONE) {
                    printf("ERR_NO_IMU\n");
                } else {
                    if (p1 < 1) p1 = 32;
                    if (p1 > 256) p1 = 256;
                    for (int i = 0; i < p1; i++) {
                        int32_t acc[3] = {0, 0, 0};
                        if (!sensor_read_accel_q12(&g_bus, acc)) { printf("ERR_IMU_READ\n"); break; }
                        printf("IMU %ld %ld %ld\n", (long)acc[0], (long)acc[1], (long)acc[2]);
                        sleep_ms(20); /* 50 Hz */
                    }
                }
            }
#endif
            else {
                printf("ERR_CMD %s\n", g_line);
            }
            fflush(stdout);
        } else if (lpos < (int)sizeof(g_line) - 2) {
            g_line[lpos++] = (char)ch;
        }
    }
}
