/*
 * Copyright 2026 Kai Cianflone.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Conventional on-target C baselines for matched silicon comparison on RP2350:
 *   - Example A: Deterministic bounded command grammar
 *   - Example B: EWMA + two-sided CUSUM sensor residual detector
 *   - Example C: Handcrafted threshold/feature gesture rules
 */
#ifndef CLASSICAL_BASELINES_H
#define CLASSICAL_BASELINES_H

#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- Example A: Deterministic RGB Command Grammar ---- */

static bool str_contains_ci(const char *hay, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0) return true;
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nl) return true;
    }
    return false;
}

static bool has_word_ci(const char *hay, const char *word) {
    size_t wl = strlen(word);
    for (const char *p = hay; *p; p++) {
        bool left_ok = (p == hay) || !isalnum((unsigned char)p[-1]);
        if (!left_ok) continue;
        size_t i = 0;
        while (i < wl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)word[i])) {
            i++;
        }
        if (i == wl && !isalnum((unsigned char)p[wl])) return true;
    }
    return false;
}

typedef struct {
    int intent;     /* 0=OFF, 1=ON, 2=COLOR, 3=BRIGHTNESS, 4=MODE, 5=UNKNOWN */
    int color;      /* 0..11 */
    int brightness; /* 0..10 (x10%) */
    int mode;       /* 0..4 */
} RgbCmdDecision;

static inline RgbCmdDecision baseline_rgb_grammar(const char *raw) {
    RgbCmdDecision d = {5, 0, 0, 0};
    if (!raw) return d;
    char s[64];
    size_t n = 0;
    for (const char *p = raw; *p && n < 48; p++) {
        char c = (char)tolower((unsigned char)*p);
        if (isalnum((unsigned char)c) || c == '%' || c == '-' || c == ' ') s[n++] = c;
        else s[n++] = ' ';
    }
    s[n] = '\0';
    if (n == 0) return d;

    if (has_word_ci(s, "or") || str_contains_ci(s, "maybe") || str_contains_ci(s, "dont know")) return d;
    static const char *BAD[] = {
        "weather", "timer", "music", "email", "sudo", "drop table", "import ", "exec",
        "alarm", "flight", "door", "volume", "router", "voltage", "overclock", "strobe", "morse", "ultraviolet"
    };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); i++) {
        if (str_contains_ci(s, BAD[i])) return d;
    }

    /* Parse integer if present (brightness bounds check 0..100 step 10) */
    for (const char *p = s; *p; p++) {
        if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)p[1]))) {
            long val = strtol(p, NULL, 10);
            if (str_contains_ci(s, "bright") || str_contains_ci(s, "dim") || str_contains_ci(s, "level") ||
                str_contains_ci(s, "percent") || str_contains_ci(s, "%") || str_contains_ci(s, "intensity") ||
                str_contains_ci(s, "output") || str_contains_ci(s, "scale") || str_contains_ci(s, "lvl")) {
                if (val >= 0 && val <= 100 && (val % 10) == 0) {
                    d.intent = 3;
                    d.brightness = (int)(val / 10);
                }
            }
            return d;
        }
    }

    /* Multi-word colors first */
    static const struct { const char *kw; int id; } CMAP[] = {
        {"warm white", 4}, {"soft white", 4}, {"cool white", 5}, {"crisp white", 5}, {"ice white", 5},
        {"pure white", 3}, {"daylight white", 3}, {"lime green", 1}, {"navy blue", 2},
        {"deep teal", 6}, {"sea teal", 6}, {"sky cyan", 7}, {"golden amber", 9}, {"honey amber", 9},
        {"sunset orange", 10}, {"magenta pink", 11}, {"rose pink", 11},
        {"red", 0}, {"crimson", 0}, {"ruby", 0}, {"green", 1}, {"emerald", 1},
        {"blue", 2}, {"cobalt", 2}, {"white", 3}, {"teal", 6}, {"cyan", 7}, {"aqua", 7},
        {"purple", 8}, {"violet", 8}, {"lavender", 8}, {"amber", 9}, {"orange", 10}, {"tangerine", 10}, {"pink", 11},
    };
    for (size_t i = 0; i < sizeof(CMAP) / sizeof(CMAP[0]); i++) {
        if (has_word_ci(s, CMAP[i].kw)) {
            d.intent = 2; d.color = CMAP[i].id; return d;
        }
    }

    static const struct { const char *kw; int id; } MMAP[] = {
        {"color cycle", 3}, {"slow fade", 1},
        {"solid", 0}, {"steady", 0}, {"static", 0},
        {"breathe", 1}, {"breathing", 1},
        {"pulse", 2}, {"pulsing", 2}, {"heartbeat", 2},
        {"rainbow", 3}, {"spectrum", 3},
        {"candle", 4}, {"flicker", 4}, {"candlelight", 4},
    };
    for (size_t i = 0; i < sizeof(MMAP) / sizeof(MMAP[0]); i++) {
        if (has_word_ci(s, MMAP[i].kw)) {
            d.intent = 4; d.mode = MMAP[i].id; return d;
        }
    }

    bool has_ctx = str_contains_ci(s, "light") || str_contains_ci(s, "led") || str_contains_ci(s, "lamp") ||
                   str_contains_ci(s, "rgb") || str_contains_ci(s, "power") || str_contains_ci(s, "board");
    if ((has_word_ci(s, "off") || has_word_ci(s, "dark") || has_word_ci(s, "darken") ||
         has_word_ci(s, "extinguish") || has_word_ci(s, "blackout") || has_word_ci(s, "kill")) &&
        (has_ctx || has_word_ci(s, "off") || has_word_ci(s, "dark")) && !has_word_ci(s, "on")) {
        d.intent = 0; return d;
    }
    if ((has_word_ci(s, "on") || has_word_ci(s, "illuminate") || has_word_ci(s, "wake") ||
         has_word_ci(s, "resume") || has_word_ci(s, "enable") || has_word_ci(s, "activate")) &&
        (has_ctx || has_word_ci(s, "on") || has_word_ci(s, "illuminate"))) {
        d.intent = 1; return d;
    }
    return d;
}

/* ---- Example B: EWMA + CUSUM Classical Anomaly Detector (Q12 fixed-point) ---- */

static inline int32_t baseline_anomaly_ewma_cusum_q12(
    const int32_t *series_q12, uint16_t seq_len,
    const int32_t *mean_q12, const int32_t *inv_std_q12
) {
    if (seq_len < 2) return 0;
    int32_t ew[3], prev[3], cp[3] = {0, 0, 0}, cn[3] = {0, 0, 0};
    for (int c = 0; c < 3; c++) {
        int32_t v = (int32_t)(((int64_t)(series_q12[c] - mean_q12[c]) * inv_std_q12[c]) >> 12);
        ew[c] = v; prev[c] = v;
    }
    int64_t res_sq = 0, diff_sq = 0;
    int32_t max_cusum = 0;
    for (uint16_t t = 1; t < seq_len; t++) {
        for (int c = 0; c < 3; c++) {
            int32_t v = (int32_t)(((int64_t)(series_q12[t * 3 + c] - mean_q12[c]) * inv_std_q12[c]) >> 12);
            int32_t err = v - ew[c];
            int32_t dv = v - prev[c];
            res_sq += ((int64_t)err * err) >> 12;
            diff_sq += ((int64_t)dv * dv) >> 12;
            ew[c] = (v + 3 * ew[c]) >> 2; /* alpha = 0.25 */
            prev[c] = v;
            int32_t ncp = cp[c] + err - 2048;
            int32_t ncn = cn[c] - err - 2048;
            cp[c] = ncp > 0 ? ncp : 0;
            cn[c] = ncn > 0 ? ncn : 0;
            if (cp[c] > max_cusum) max_cusum = cp[c];
            if (cn[c] > max_cusum) max_cusum = cn[c];
        }
    }
    int32_t mean_res = (int32_t)(res_sq / ((int64_t)(seq_len - 1) * 3));
    int32_t mean_diff = (int32_t)(diff_sq / ((int64_t)(seq_len - 1) * 3));
    int32_t flat_pen = (mean_diff < 1) ? (5 * 4096) : 0;
    return mean_res + ((max_cusum * 614) >> 12) + flat_pen;
}

/* ---- Example C: Handcrafted Threshold/Feature Gesture Rules (Q12 fixed-point) ---- */

static inline int baseline_gesture_rules(const int32_t *series_q12, uint16_t seq_len) {
    if (seq_len < 10) return 0;
    int64_t sum_x = 0;
    int32_t min_x = 0x7FFFFFFF, max_x = -0x7FFFFFFF;
    for (uint16_t t = 0; t < seq_len; t++) {
        int32_t vx = series_q12[t * 3 + 0];
        sum_x += vx;
        if (vx < min_x) min_x = vx;
        if (vx > max_x) max_x = vx;
    }
    int32_t mean_x = (int32_t)(sum_x / seq_len);
    int zc_x = 0;
    int prev_s = (series_q12[0] >= mean_x) ? 1 : -1;
    for (uint16_t t = 1; t < seq_len; t++) {
        int s = (series_q12[t * 3 + 0] >= mean_x) ? 1 : -1;
        if (s != prev_s) { zc_x++; prev_s = s; }
    }
    if ((max_x - min_x) > (int32_t)(1.35f * 4096.0f) && zc_x >= 4) return 1; /* SHAKE */

    int first_hi = -1, last_hi = -1, hi_cnt = 0;
    for (uint16_t t = 0; t < seq_len; t++) {
        if ((series_q12[t * 3 + 2] - 4096) > (int32_t)(0.75f * 4096.0f)) {
            if (first_hi < 0) first_hi = (int)t;
            last_hi = (int)t;
            hi_cnt++;
        }
    }
    if (hi_cnt >= 2 && (last_hi - first_hi) >= 6) return 2; /* DOUBLE_TAP */

    int64_t tx = 0, ty = 0, tz = 0;
    for (uint16_t t = seq_len - 10; t < seq_len; t++) {
        tx += series_q12[t * 3 + 0];
        ty += series_q12[t * 3 + 1];
        tz += series_q12[t * 3 + 2];
    }
    int32_t mx = (int32_t)(tx / 10), my = (int32_t)(ty / 10), mz = (int32_t)(tz / 10);
    if (mz > (int32_t)(0.20f * 4096.0f) && (my < (int32_t)(0.45f * 4096.0f) && my > -(int32_t)(0.45f * 4096.0f))) {
        if (mx < -(int32_t)(0.48f * 4096.0f)) return 3; /* TILT_LEFT */
        if (mx >  (int32_t)(0.48f * 4096.0f)) return 4; /* TILT_RIGHT */
    }
    return 0; /* NO_GESTURE */
}

#endif /* CLASSICAL_BASELINES_H */
