/*
 * Copyright 2026 Kai Cianflone.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Host C11 test & differential evaluation driver for loom_embedded.c.
 * Compiled with -fsanitize=address,undefined -Wall -Wextra -Werror.
 *
 * Usage:
 *   test_runtime_c selftest
 *   test_runtime_c classify_tokens <model.lnem> <exec_mode> <tok0,tok1,...>
 *   test_runtime_c classify_series <model.lnem> <exec_mode> <q12_csv>
 *   test_runtime_c anomaly_series  <model.lnem> <exec_mode> <q12_csv>
 *   test_runtime_c batch_tokens    <model.lnem> <exec_mode> <input.txt>
 *   test_runtime_c batch_series    <model.lnem> <exec_mode> <input.txt>
 *   test_runtime_c batch_anomaly   <model.lnem> <exec_mode> <input.txt>
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../runtime/loom_embedded.h"
#include "../runtime/loom_verify_adapter.h"

static LoomWorkspace g_ws;

static uint8_t *read_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); fprintf(stderr, "Empty file %s\n", path); exit(2); }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); exit(2); }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    *out_len = n;
    return buf;
}

static int run_kernel_unit_tests(void) {
    loom_runtime_init();

    /* 1. Bit-exact INT4 scalar vs SIMD parity across random-ish patterns */
    enum { R = 16, C = 64 };
    uint8_t codes4[R * (C / 2)];
    int32_t scales[R];
    int32_t xq[C];
    uint32_t xqp[C / 2];
    int32_t out_s[R], out_v[R];

    uint32_t st = 123456789u;
    for (int i = 0; i < (int)sizeof(codes4); i++) {
        st = st * 1103515245u + 12345u;
        codes4[i] = (uint8_t)(st >> 16);
    }
    for (int r = 0; r < R; r++) {
        st = st * 1103515245u + 12345u;
        scales[r] = 1000 + (int32_t)((st >> 16) % 50000u);
    }
    for (int c = 0; c < C; c += 2) {
        st = st * 1103515245u + 12345u;
        int16_t a0 = (int16_t)((int32_t)((st >> 16) % 255u) - 127);
        st = st * 1103515245u + 12345u;
        int16_t a1 = (int16_t)((int32_t)((st >> 16) % 255u) - 127);
        xq[c] = a0; xq[c + 1] = a1;
        xqp[c >> 1] = ((uint32_t)(uint16_t)a1 << 16) | (uint16_t)a0;
    }

    loom_matvec_int4_scalar(codes4, scales, xq, out_s, 0, R, C, 8192);
    loom_matvec_int4_simd(codes4, scales, xqp, out_v, 0, R, C, 8192);
    for (int r = 0; r < R; r++) {
        if (out_s[r] != out_v[r]) {
            fprintf(stderr, "INT4 parity fail row %d: %d vs %d\n", r, out_s[r], out_v[r]);
            return 1;
        }
    }

    /* 2. Bit-exact INT8 scalar vs SIMD parity */
    uint8_t codes8[R * C];
    for (int i = 0; i < (int)sizeof(codes8); i++) {
        st = st * 1103515245u + 12345u;
        int8_t v = (int8_t)((int32_t)((st >> 16) % 255u) - 127);
        codes8[i] = (uint8_t)v;
    }
    loom_matvec_int8_scalar(codes8, scales, xq, out_s, 0, R, C, 8192);
    loom_matvec_int8_simd(codes8, scales, xqp, out_v, 0, R, C, 8192);
    for (int r = 0; r < R; r++) {
        if (out_s[r] != out_v[r]) {
            fprintf(stderr, "INT8 parity fail row %d: %d vs %d\n", r, out_s[r], out_v[r]);
            return 1;
        }
    }

    /* 3. Header validation negative tests */
    uint8_t bad_blob[128];
    memset(bad_blob, 0, sizeof(bad_blob));
    LoomModel m;
    assert(loom_model_init(&m, bad_blob, sizeof(bad_blob)) == LOOM_ERR_BAD_MAGIC);
    LoomModelHeader h;
    memset(&h, 0, sizeof(h));
    h.magic = LOOM_MAGIC;
    h.version = 99;
    memcpy(bad_blob, &h, sizeof(h));
    assert(loom_model_init(&m, bad_blob, sizeof(bad_blob)) == LOOM_ERR_BAD_VERSION);

    /* 4. Optional LoomVerify adapter receipt checks */
    LoomVerifyReceipt rec;
    memset(&rec, 0, sizeof(rec));
    rec.magic = LOOM_VERIFY_RECEIPT_MAGIC;
    rec.version = LOOM_VERIFY_RECEIPT_VERSION;
    rec.target_acc_bits = 32;
    rec.model_payload_crc32 = 0x12345678u;
    rec.max_required_signed_bits = 22;
    rec.all_supported_ops_safe = 1;
    m.hdr.payload_crc32 = 0x12345678u;
    assert(loom_verify_receipt_matches_model(&m, &rec) == true);
    rec.max_required_signed_bits = 33;
    assert(loom_verify_receipt_matches_model(&m, &rec) == false);

    printf("SELFTEST_OK\n");
    return 0;
}

static int parse_u16_csv(const char *s, uint16_t *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint16_t)v;
        p = end;
        if (*p == ',' || *p == ' ') p++;
    }
    return n;
}

static int parse_i32_csv(const char *s, int32_t *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int32_t)v;
        p = end;
        if (*p == ',' || *p == ' ') p++;
    }
    return n;
}

static void print_class_json(const LoomModel *m, const LoomClassResult *res) {
    printf("{\"pred\":[");
    for (uint16_t hi = 0; hi < m->hdr.n_out_heads; hi++) {
        printf("%s%u", hi ? "," : "", res->pred_class[hi]);
    }
    printf("],\"margin\":[");
    for (uint16_t hi = 0; hi < m->hdr.n_out_heads; hi++) {
        printf("%s%d", hi ? "," : "", res->margin_q12[hi]);
    }
    printf("],\"logits\":[");
    for (uint16_t hi = 0; hi < m->hdr.n_out_heads; hi++) {
        printf("%s[", hi ? "," : "");
        for (uint16_t c = 0; c < m->hdr.out_dims[hi]; c++) {
            printf("%s%d", c ? "," : "", res->logits[hi][c]);
        }
        printf("]");
    }
    printf("],\"sat\":%u}\n", res->sat_clamp_count);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <selftest|batch_tokens|batch_series|batch_anomaly> ...\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "selftest") == 0) {
        return run_kernel_unit_tests();
    }
    if (argc < 5) return 2;

    size_t blob_len = 0;
    uint8_t *blob = read_all(argv[2], &blob_len);
    int exec_mode = atoi(argv[3]);

    LoomModel m;
    LoomStatus st = loom_model_init(&m, blob, blob_len);
    if (st != LOOM_OK) {
        fprintf(stderr, "loom_model_init failed: %d\n", (int)st);
        free(blob);
        return 3;
    }

    FILE *f = fopen(argv[4], "r");
    if (!f) { fprintf(stderr, "Cannot open input %s\n", argv[4]); free(blob); return 2; }

    static char line[32768];
    while (fgets(line, sizeof(line), f)) {
        size_t L = strlen(line);
        while (L > 0 && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = '\0';
        if (L == 0) continue;

        if (strcmp(argv[1], "batch_tokens") == 0) {
            uint16_t toks[LOOM_MAX_CTX];
            int n = parse_u16_csv(line, toks, LOOM_MAX_CTX);
            LoomClassResult res;
            st = loom_infer_tokens_classify(&m, &g_ws, toks, (uint16_t)n, (LoomExecMode)exec_mode, &res);
            if (st != LOOM_OK) { printf("{\"err\":%d}\n", (int)st); continue; }
            print_class_json(&m, &res);
        } else if (strcmp(argv[1], "batch_series") == 0) {
            int32_t vals[LOOM_MAX_CTX * LOOM_MAX_IN_DIM];
            int n = parse_i32_csv(line, vals, LOOM_MAX_CTX * LOOM_MAX_IN_DIM);
            int seq_len = n / (int)m.hdr.in_dim;
            LoomClassResult res;
            st = loom_infer_series_classify(&m, &g_ws, vals, (uint16_t)seq_len, (LoomExecMode)exec_mode, &res);
            if (st != LOOM_OK) { printf("{\"err\":%d}\n", (int)st); continue; }
            print_class_json(&m, &res);
        } else if (strcmp(argv[1], "batch_anomaly") == 0) {
            int32_t vals[LOOM_MAX_CTX * LOOM_MAX_IN_DIM];
            int n = parse_i32_csv(line, vals, LOOM_MAX_CTX * LOOM_MAX_IN_DIM);
            int seq_len = n / (int)m.hdr.in_dim;
            LoomAnomalyResult res;
            st = loom_infer_series_anomaly(&m, &g_ws, vals, (uint16_t)seq_len, (LoomExecMode)exec_mode, &res);
            if (st != LOOM_OK) { printf("{\"err\":%d}\n", (int)st); continue; }
            printf("{\"mse_q12\":%d,\"max_step_q12\":%d,\"is_anomaly\":%s,\"sat\":%u}\n",
                   res.mse_q12, res.max_step_err_q12, res.is_anomaly ? "true" : "false", res.sat_clamp_count);
        }
    }

    fclose(f);
    free(blob);
    return 0;
}
