/*
 * Copyright 2026 Kai Cianflone.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Optional LoomVerify Contract Adapter Boundary (Public Interface Only).
 *
 * The LoomNano Embedded Starter Kit builds and runs with zero dependency on
 * LoomVerify or any commercial verification package. This header defines an
 * optional, self-contained metadata contract that an external accumulator
 * verification tool (such as LoomVerify) can attach to an exported model
 * package for load-time compatibility auditing.
 *
 * Important scope note:
 *   An accumulator safety receipt proves only bounded integer arithmetic
 *   absence of overflow under its declared input domain. It does NOT prove
 *   task accuracy, model generalization, or full-system safety.
 */
#ifndef LOOM_VERIFY_ADAPTER_H
#define LOOM_VERIFY_ADAPTER_H

#include <stdbool.h>
#include <stdint.h>
#include "loom_embedded.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_VERIFY_RECEIPT_MAGIC   0x564D4E4Cu /* "LNMV" */
#define LOOM_VERIFY_RECEIPT_VERSION 1u

typedef struct {
    uint32_t magic;
    uint16_t version;
    uint16_t target_acc_bits;     /* e.g. 32 for RP2350 int32_t SMLAD accumulator */
    uint32_t model_payload_crc32; /* Must match LoomModelHeader.payload_crc32 */
    int32_t  act_min;             /* Declared input activation range min (e.g. -127) */
    int32_t  act_max;             /* Declared input activation range max (e.g. +127) */
    uint16_t supported_ops_proved;
    uint16_t unsupported_ops_skipped;
    uint8_t  max_required_signed_bits;
    uint8_t  all_supported_ops_safe;
    uint16_t reserved;
} LoomVerifyReceipt;

static inline bool loom_verify_receipt_matches_model(
    const LoomModel *m, const LoomVerifyReceipt *r
) {
    if (!m || !r) return false;
    if (r->magic != LOOM_VERIFY_RECEIPT_MAGIC) return false;
    if (r->version != LOOM_VERIFY_RECEIPT_VERSION) return false;
    if (r->model_payload_crc32 != m->hdr.payload_crc32) return false;
    if (!r->all_supported_ops_safe) return false;
    if (r->max_required_signed_bits > r->target_acc_bits) return false;
    return true;
}

#ifdef __cplusplus
}
#endif

#endif /* LOOM_VERIFY_ADAPTER_H */
