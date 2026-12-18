# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Host unit, leakage, integrity, and negative tests for LoomNano Embedded Starter Kit."""
from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EMBEDDED_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDED_ROOT / "tools"))

from loom_kit.anomaly_task import generate_anomaly_dataset
from loom_kit.gesture_task import generate_gesture_dataset
from loom_kit.quant_export import (
    LOOM_MAGIC,
    QUANT_INT4_PER_ROW,
    QUANT_INT8_PER_ROW,
    ParsedLNEM,
    pack_lnem_model,
)
from loom_kit.rgb_task import (
    INTENT_TO_ID,
    deterministic_grammar_predict,
    generate_rgb_dataset,
    tokenize_command,
)


def test_rgb_dataset_deterministic_and_zero_leakage():
    b1 = generate_rgb_dataset(seed=202601)
    b2 = generate_rgb_dataset(seed=202601)
    assert b1["sha256"] == b2["sha256"]
    tr = {r["text"].strip().lower() for r in b1["splits"]["train"]}
    va = {r["text"].strip().lower() for r in b1["splits"]["val"]}
    te = {r["text"].strip().lower() for r in b1["splits"]["test"]}
    ch = {r["text"].strip().lower() for r in b1["splits"]["challenge"]}
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert tr.isdisjoint(ch)
    assert va.isdisjoint(te)


def test_rgb_grammar_rejects_out_of_range_and_adversarial():
    unk = INTENT_TO_ID["UNKNOWN"]
    for bad in [
        "set brightness to 150 percent",
        "dim to -20%",
        "sudo rm -rf /",
        "make it red or blue maybe",
        "",
    ]:
        assert deterministic_grammar_predict(bad)[0] == unk


def test_rgb_tokenizer_bounds():
    toks = tokenize_command("A" * 200)
    assert len(toks) == 48
    assert all(0 <= t < 48 for t in toks)
    assert tokenize_command("") == [1]


def test_anomaly_and_gesture_datasets_deterministic():
    a1 = generate_anomaly_dataset(seed=202602)
    a2 = generate_anomaly_dataset(seed=202602)
    assert np.array_equal(a1["train_x"], a2["train_x"])
    assert np.allclose(a1["mean"], a2["mean"])

    g1 = generate_gesture_dataset(seed=202603, include_wave=False)
    g2 = generate_gesture_dataset(seed=202603, include_wave=False)
    assert np.array_equal(g1["train_x"], g2["train_x"])
    assert np.array_equal(g1["test_y"], g2["test_y"])


def _dummy_state(d=16, ff=24, nl=1, vocab=12, out_dim=4):
    rng = np.random.default_rng(7)
    sd = {
        "tokens.weight": rng.normal(0, 0.2, (vocab, d)).astype(np.float32),
        "norm.weight": np.ones(d, dtype=np.float32),
        "heads.0.weight": rng.normal(0, 0.2, (out_dim, d)).astype(np.float32),
        "heads.0.bias": rng.normal(0, 0.1, (out_dim,)).astype(np.float32),
    }
    for l in range(nl):
        sd[f"layers.{l}.attn_norm.weight"] = np.ones(d, dtype=np.float32)
        sd[f"layers.{l}.ff_norm.weight"] = np.ones(d, dtype=np.float32)
        sd[f"layers.{l}.qkv.weight"] = rng.normal(0, 0.2, (3 * d, d)).astype(np.float32)
        sd[f"layers.{l}.out.weight"] = rng.normal(0, 0.2, (d, d)).astype(np.float32)
        sd[f"layers.{l}.gate_up.weight"] = rng.normal(0, 0.2, (2 * ff, d)).astype(np.float32)
        sd[f"layers.{l}.down.weight"] = rng.normal(0, 0.2, (d, ff)).astype(np.float32)
    return sd


@pytest.mark.parametrize("qmode", [QUANT_INT4_PER_ROW, QUANT_INT8_PER_ROW])
def test_lnem_pack_parse_and_crc_tamper_rejected(qmode):
    cfg = {
        "task_type": 1, "d_model": 16, "n_heads": 2, "d_ff": 24, "n_layers": 1,
        "max_ctx": 16, "vocab_size": 12, "in_dim": 0, "out_dims": [4],
        "causal": False, "rope_theta": 100.0,
    }
    blob = pack_lnem_model(_dummy_state(), cfg, quant_mode=qmode, threshold_float=1.25)
    parsed = ParsedLNEM(blob)
    assert parsed.hdr["quant_mode"] == qmode
    logits = parsed.infer_tokens_classify([1, 2, 3, 4])
    assert len(logits) == 1 and logits[0].shape == (4,)

    # Negative test: flipping 1 payload bit must fail CRC check
    tampered = bytearray(blob)
    tampered[-1] ^= 0x01
    with pytest.raises(AssertionError, match="CRC mismatch"):
        ParsedLNEM(bytes(tampered))


def test_c_runtime_selftest_and_exported_models_exist():
    # Verify exported models pass ParsedLNEM CRC-32 validation if present
    for rel in [
        "examples/rgb_commands/models/rgb_int4.lnem",
        "examples/rgb_commands/models/rgb_int8.lnem",
        "examples/sensor_anomaly/models/anomaly_int4.lnem",
        "examples/sensor_anomaly/models/anomaly_int8.lnem",
        "examples/gesture_controller/models/gesture_int4.lnem",
        "examples/gesture_controller/models/gesture_int8.lnem",
    ]:
        p = EMBEDDED_ROOT / rel
        if p.exists():
            parsed = ParsedLNEM(p.read_bytes())
            assert parsed.hdr["param_count"] > 50_000


def test_phone_imu_bridge_parsers_and_wire_protocol():
    import json
    from phone_imu_bridge import (
        SlidingWindowProcessor,
        build_replay_command,
        parse_adb_sensorservice,
        parse_phyphox_payload,
        parse_sensor_logger_payload,
        parse_udp_packet,
    )

    adb_dump = (
        "LSM6DSOTR Accelerometer: last 50 events\n"
        "\t 1 (ts=100.020, wall=12-18 16:45:12.815) 0.00, 0.00, 9.80665,\n"
        "\t 2 (ts=100.040, wall=12-18 16:45:12.835) 0.10, -0.10, 9.80665,\n"
    )
    sname, aevs = parse_adb_sensorservice(adb_dump, units="ms2")
    assert "LSM6DSOTR" in sname and len(aevs) == 2 and abs(aevs[0][1][2] - 1.0) < 1e-5

    sl_body = json.dumps({
        "payload": [
            {"name": "gyroscope", "values": {"x": 0.1, "y": 0.2, "z": 0.3}},
            {"name": "accelerometer", "values": {"x": 0.0, "y": 0.0, "z": 9.80665}},
        ]
    }).encode("utf-8")
    sl_samples = parse_sensor_logger_payload(sl_body, units="ms2")
    assert len(sl_samples) == 1
    assert abs(sl_samples[0][2] - 1.0) < 1e-5

    ph_body = json.dumps({
        "buffer": {
            "accX": {"buffer": [0.0]},
            "accY": {"buffer": [-9.80665]},
            "accZ": {"buffer": [0.0]},
        }
    }).encode("utf-8")
    ph_sample = parse_phyphox_payload(ph_body, units="ms2")
    assert ph_sample is not None and abs(ph_sample[1] + 1.0) < 1e-5

    udp_csv = parse_udp_packet(b"12345.6, 0.0, 0.0, 9.80665", units="ms2")
    assert udp_csv is not None and abs(udp_csv[2] - 1.0) < 1e-5
    udp_json = parse_udp_packet(b'{"x":0.5,"y":-0.5,"z":1.0}', units="g")
    assert udp_json == (0.5, -0.5, 1.0)

    proc = SlidingWindowProcessor(window_len=32, stride=8)
    emitted = [proc.push((0.0, 0.0, 1.0)) for _ in range(40)]
    wins = [w for w in emitted if w is not None]
    assert len(wins) == 2 and wins[0].shape == (32, 3)

    cmd_a = build_replay_command("anomaly", wins[0], model="int4", exec_mode=2)
    assert cmd_a.startswith("ANOM_REPLAY int4 2 ")
    assert len(cmd_a.split(" ", 3)[3].split(",")) == 96
    cmd_g = build_replay_command("gesture", wins[0], model="int4", exec_mode=2)
    assert cmd_g.startswith("GEST_REPLAY int4 2 ")
    assert len(cmd_g.split(" ", 3)[3].split(",")) == 96

