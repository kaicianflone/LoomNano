# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Example C — Trainable 3-axis IMU gesture controller.

Explicit provenance:
  Deterministic synthetic 3-axis accelerometer gesture dataset (50 Hz, 32-sample
  window = 0.64 s, stride 8 = 0.16 s) modeling personalized user motion sessions
  with independent held-out sessions and an out-of-vocabulary distractor motion set.
  Supports optional 6th custom class (`WAVE`) for the learn-by-doing user tutorial.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

SAMPLE_RATE_HZ = 50.0
WINDOW_LEN = 32
STRIDE = 8
IN_DIM = 3

BASE_CLASSES = ["NO_GESTURE", "SHAKE", "DOUBLE_TAP", "TILT_LEFT", "TILT_RIGHT"]
EXTENDED_CLASSES = BASE_CLASSES + ["WAVE"]


def _gen_gesture_window(rng: np.random.Generator, cls_name: str, session_bias: np.ndarray) -> np.ndarray:
    """Synthesize a realistic 32-sample (0.64 s @ 50 Hz) 3-axis accelerometer window in g."""
    t = np.arange(WINDOW_LEN, dtype=np.float64) / SAMPLE_RATE_HZ
    w = np.zeros((WINDOW_LEN, 3), dtype=np.float64)
    w[:, 2] = 1.0  # nominal +1g vertical gravity
    w += session_bias[None, :]
    noise = rng.normal(0.0, rng.uniform(0.025, 0.055), size=(WINDOW_LEN, 3))

    if cls_name == "NO_GESTURE":
        # Resting or very gentle hand micro-drift
        w[:, 0] += rng.uniform(-0.12, 0.12) + 0.04 * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t)
        w[:, 1] += rng.uniform(-0.12, 0.12) + 0.04 * np.cos(2 * np.pi * rng.uniform(0.5, 1.5) * t)
    elif cls_name == "SHAKE":
        # Rapid lateral oscillation (4.5-7.5 Hz) mostly on X/Y with envelope
        f = rng.uniform(4.5, 7.5)
        amp = rng.uniform(0.85, 1.65)
        ph = rng.uniform(0, 2 * np.pi)
        env = np.sin(np.pi * np.linspace(0.05, 0.95, WINDOW_LEN))
        w[:, 0] += amp * env * np.sin(2 * np.pi * f * t + ph)
        w[:, 1] += 0.45 * amp * env * np.cos(2 * np.pi * f * t + ph)
        w[:, 2] += 0.25 * amp * env * np.sin(2 * np.pi * (f * 0.8) * t)
    elif cls_name == "DOUBLE_TAP":
        # Two sharp Z-axis impulses separated by 180-320 ms (9-16 samples)
        p1 = int(rng.integers(5, 11))
        gap = int(rng.integers(9, 15))
        p2 = min(WINDOW_LEN - 4, p1 + gap)
        for p in (p1, p2):
            amp = rng.uniform(1.1, 2.0)
            w[p, 2] += amp
            if p + 1 < WINDOW_LEN:
                w[p + 1, 2] -= 0.45 * amp
            if p - 1 >= 0:
                w[p - 1, 2] += 0.2 * amp
            w[p, 0] += rng.uniform(-0.25, 0.25)
    elif cls_name == "TILT_LEFT":
        # Smooth roll toward -X (~35-65 deg) shifting gravity from +Z to -X
        ang_max = np.deg2rad(rng.uniform(35.0, 68.0))
        profile = ang_max * (1.0 / (1.0 + np.exp(-10.0 * (np.linspace(-0.4, 0.6, WINDOW_LEN)))))
        w[:, 0] = -np.sin(profile) + session_bias[0]
        w[:, 2] = np.cos(profile) + session_bias[2]
        w[:, 1] += rng.uniform(-0.15, 0.15)
    elif cls_name == "TILT_RIGHT":
        # Smooth roll toward +X (~35-65 deg) shifting gravity from +Z to +X
        ang_max = np.deg2rad(rng.uniform(35.0, 68.0))
        profile = ang_max * (1.0 / (1.0 + np.exp(-10.0 * (np.linspace(-0.4, 0.6, WINDOW_LEN)))))
        w[:, 0] = np.sin(profile) + session_bias[0]
        w[:, 2] = np.cos(profile) + session_bias[2]
        w[:, 1] += rng.uniform(-0.15, 0.15)
    elif cls_name == "WAVE":
        # Custom 6th user class for tutorial: slow figure-8 / Y-Z sweeping wave (1.8-2.8 Hz)
        f = rng.uniform(1.8, 2.8)
        ph = rng.uniform(0, 2 * np.pi)
        w[:, 1] += rng.uniform(0.75, 1.25) * np.sin(2 * np.pi * f * t + ph)
        w[:, 2] += rng.uniform(0.55, 0.95) * np.cos(2 * np.pi * f * t + ph)
        w[:, 0] += rng.uniform(-0.2, 0.2) * np.sin(2 * np.pi * f * t)
    elif cls_name == "UNKNOWN_MOTION":
        # Hard distractors: single tap, random walking bump, upside-down flip, diagonal arc
        mode = int(rng.integers(0, 4))
        if mode == 0:
            # Single tap (should NOT trigger DOUBLE_TAP!)
            p1 = int(rng.integers(8, 22))
            w[p1, 2] += rng.uniform(1.0, 1.7)
            w[p1 + 1, 2] -= 0.4
        elif mode == 1:
            # Slow Y-axis pitch forward (not left/right tilt)
            ang = np.deg2rad(rng.uniform(35.0, 60.0)) * np.linspace(0.0, 1.0, WINDOW_LEN)
            w[:, 1] = np.sin(ang)
            w[:, 2] = np.cos(ang)
        elif mode == 2:
            # Slow circular drift / walking jitter
            w[:, 0] += 0.35 * np.sin(2 * np.pi * 1.4 * t)
            w[:, 1] += 0.35 * np.cos(2 * np.pi * 1.4 * t)
            w[:, 2] += 0.25 * np.sin(2 * np.pi * 2.1 * t)
        else:
            # Inverted static hold (-1g on Z)
            w[:, 2] = -0.95 + rng.uniform(-0.08, 0.08)
    else:
        raise ValueError(f"Unknown gesture class: {cls_name}")

    return (w + noise).astype(np.float32)


def generate_gesture_dataset(
    seed: int = 202603,
    include_wave: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate independent personalized sessions split strictly by session (zero overlap)."""
    rng = np.random.default_rng(seed)
    classes = list(EXTENDED_CLASSES if include_wave else BASE_CLASSES)

    def make_sessions(n_sessions: int, per_class: int, include_unknown: bool = False):
        xs, ys = [], []
        for _ in range(n_sessions):
            # Per-session slight mounting/grip bias
            sb = rng.uniform(-0.06, 0.06, size=3)
            for ci, cname in enumerate(classes):
                for _ in range(per_class):
                    xs.append(_gen_gesture_window(rng, cname, sb))
                    ys.append(ci)
            if include_unknown:
                # Unknown/other distractor motions labeled as NO_GESTURE (0) or tracked separately
                for _ in range(per_class):
                    xs.append(_gen_gesture_window(rng, "UNKNOWN_MOTION", sb))
                    ys.append(-1)  # sentinel for unknown-motion distractor
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)

    train_x, train_y = make_sessions(n_sessions=12, per_class=35, include_unknown=False)
    # Also mix a modest number of distractor windows labeled NO_GESTURE in training so model learns background
    bg_x, _ = make_sessions(n_sessions=4, per_class=25, include_unknown=True)
    bg_only = bg_x[len(classes) * 4 * 25 :] if False else np.asarray(
        [_gen_gesture_window(rng, "UNKNOWN_MOTION", rng.uniform(-0.06, 0.06, size=3)) for _ in range(180)],
        dtype=np.float32,
    )
    train_x = np.concatenate([train_x, bg_only], axis=0)
    train_y = np.concatenate([train_y, np.zeros(len(bg_only), dtype=np.int32)], axis=0)

    val_x, val_y = make_sessions(n_sessions=4, per_class=18, include_unknown=True)
    test_x, test_y = make_sessions(n_sessions=6, per_class=25, include_unknown=True)

    # Fit normalization strictly on training windows ONLY
    mean = train_x.reshape(-1, 3).mean(axis=0).astype(np.float32)
    std = np.maximum(train_x.reshape(-1, 3).std(axis=0), 1e-4).astype(np.float32)

    meta = {
        "seed": seed,
        "provenance": "SYNTHETIC_PERSONALIZED_IMU_BENCHMARK",
        "generalization_scope": "personalized_heldout_sessions",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_len": WINDOW_LEN,
        "stride": STRIDE,
        "in_dim": IN_DIM,
        "classes": classes,
        "norm_mean": mean.tolist(),
        "norm_std": std.tolist(),
        "train_windows": int(len(train_x)),
        "val_windows": int(len(val_x)),
        "test_windows": int(len(test_x)),
        "test_known_windows": int(np.sum(test_y >= 0)),
        "test_unknown_windows": int(np.sum(test_y < 0)),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = "gesture_dataset_6cls.npz" if include_wave else "gesture_dataset.npz"
        np.savez_compressed(
            out_dir / fname,
            train_x=train_x, train_y=train_y,
            val_x=val_x, val_y=val_y,
            test_x=test_x, test_y=test_y,
            mean=mean, std=std,
        )
        meta["npz_sha256"] = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        (out_dir / ("gesture_meta_6cls.json" if include_wave else "gesture_meta.json")).write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "meta": meta,
        "classes": classes,
        "mean": mean,
        "std": std,
        "train_x": train_x, "train_y": train_y,
        "val_x": val_x, "val_y": val_y,
        "test_x": test_x, "test_y": test_y,
    }


# -------------------- Classical Baselines (Same Frozen Splits) --------------------

def extract_gesture_features(x: np.ndarray) -> np.ndarray:
    """18 classical time-domain IMU features per 3-axis window."""
    feats = []
    for w in x:
        f = []
        for c in range(3):
            v = w[:, c]
            f.extend([
                float(np.mean(v)),
                float(np.std(v)),
                float(np.max(v) - np.min(v)),
                float(np.max(np.abs(v - np.mean(v)))),
                float(np.sum(np.diff(np.sign(v - np.mean(v))) != 0)),
                float(np.mean(v[-8:]) - np.mean(v[:8])),
            ])
        feats.append(f)
    return np.asarray(feats, dtype=np.float32)


def threshold_rule_predict(x: np.ndarray) -> np.ndarray:
    """Simple hand-crafted threshold/feature rules baseline (also implemented on-target in C)."""
    preds = np.zeros(len(x), dtype=np.int32)
    for i, w in enumerate(x):
        vx, vy, vz = w[:, 0], w[:, 1], w[:, 2]
        ptp_x = float(np.max(vx) - np.min(vx))
        zc_x = int(np.sum(np.diff(np.sign(vx - np.mean(vx))) != 0))
        # Shake: strong oscillation + multiple zero crossings on X
        if ptp_x > 1.35 and zc_x >= 4:
            preds[i] = 1
            continue
        # Double tap: >=2 sharp peaks on Z separated by >=6 samples
        z_hi = np.where((vz - 1.0) > 0.75)[0]
        if len(z_hi) >= 2 and (int(z_hi[-1]) - int(z_hi[0])) >= 6:
            preds[i] = 2
            continue
        # Tilt left / right: strong sustained mean on X near end of window while Z > 0
        tail_x = float(np.mean(vx[-10:]))
        tail_y = float(np.mean(vy[-10:]))
        tail_z = float(np.mean(vz[-10:]))
        if tail_z > 0.2 and abs(tail_y) < 0.45:
            if tail_x < -0.48:
                preds[i] = 3
                continue
            if tail_x > 0.48:
                preds[i] = 4
                continue
        preds[i] = 0
    return preds


def evaluate_gesture_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    """Evaluate macro-F1, confusion matrix, unknown rejection, and false triggers per replay hour."""
    known_mask = y_true >= 0
    unk_mask = y_true < 0
    yk_true = y_true[known_mask]
    yk_pred = y_pred[known_mask]
    macro_f1 = float(f1_score(yk_true, yk_pred, average="macro", labels=list(range(len(classes))), zero_division=0))
    acc = float(np.mean(yk_true == yk_pred))
    cm = confusion_matrix(yk_true, yk_pred, labels=list(range(len(classes)))).tolist()

    # Unknown / distractor motion should predict NO_GESTURE (0)
    unk_total = int(np.sum(unk_mask))
    unk_rejected = int(np.sum(y_pred[unk_mask] == 0)) if unk_total > 0 else 0
    # False triggers: predicting an active gesture (>0) on NO_GESTURE or UNKNOWN_MOTION
    neg_mask = (y_true == 0) | unk_mask
    neg_total = int(np.sum(neg_mask))
    false_triggers = int(np.sum(y_pred[neg_mask] > 0))
    neg_duration_s = neg_total * (STRIDE / SAMPLE_RATE_HZ)
    ft_per_hour = (false_triggers / max(1e-6, neg_duration_s)) * 3600.0

    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "unknown_rejection_rate": round(unk_rejected / max(1, unk_total), 4),
        "unknown_rejected_count": f"{unk_rejected}/{unk_total}",
        "false_triggers": f"{false_triggers}/{neg_total}",
        "false_triggers_per_replay_hour": round(ft_per_hour, 2),
        "confusion_matrix": cm,
        "classes": classes,
    }
