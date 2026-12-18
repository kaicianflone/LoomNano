# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Example B — Learned normal sensor behavior & local anomaly detection.

Explicit provenance:
  Deterministic synthetic tabletop 3-axis accelerometer/vibration + slow thermal-tilt
  benchmark (50 Hz, 32-sample window = 0.64 s, stride 8 = 0.16 s). Intended for
  repeatable bench validation and USB hardware-replay on RP2350 when no live external
  I2C sensor is attached. Not a safety-critical monitoring system.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

SAMPLE_RATE_HZ = 50.0
WINDOW_LEN = 32
STRIDE = 8
IN_DIM = 3

ANOMALY_TYPES = ["spike", "drift", "flatline", "pattern_shift"]


def _simulate_normal_session(rng: np.random.Generator, length: int = 360) -> np.ndarray:
    """Normal tabletop vibration + gentle slow orientation/thermal variation (3 channels)."""
    t = np.arange(length, dtype=np.float64) / SAMPLE_RATE_HZ
    f0 = rng.uniform(2.2, 4.2)  # fundamental fan/motor vibration Hz
    amp_x = rng.uniform(0.18, 0.34)
    amp_y = rng.uniform(0.14, 0.28)
    amp_z = rng.uniform(0.08, 0.16)
    ph_x = rng.uniform(0, 2 * np.pi)
    ph_y = ph_x + rng.uniform(0.4, 0.9)  # consistent phase coupling
    ph_z = ph_x + rng.uniform(1.1, 1.8)
    dc_x = rng.uniform(-0.08, 0.08)
    dc_y = rng.uniform(-0.08, 0.08)
    dc_z = 1.0 + rng.uniform(-0.04, 0.04)  # gravity baseline ~1g

    x = dc_x + amp_x * np.sin(2 * np.pi * f0 * t + ph_x) + 0.04 * np.sin(4 * np.pi * f0 * t + ph_x)
    y = dc_y + amp_y * np.sin(2 * np.pi * f0 * t + ph_y) + 0.03 * np.cos(4 * np.pi * f0 * t + ph_y)
    z = dc_z + amp_z * np.sin(2 * np.pi * f0 * t + ph_z)
    noise = rng.normal(0.0, 0.015, size=(length, 3))
    return (np.stack([x, y, z], axis=1) + noise).astype(np.float32)


def _inject_anomaly(
    base: np.ndarray, rng: np.random.Generator, kind: str
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Inject a labeled anomaly interval into a copy of a normal session."""
    sig = base.copy()
    n = len(sig)
    start = int(rng.integers(96, n - 120))
    dur = int(rng.integers(40, 72))
    end = min(n - 8, start + dur)
    labels = np.zeros(n, dtype=np.int32)
    labels[start:end] = 1

    if kind == "spike":
        # Periodic sharp mechanical impact spikes inside the event window
        for k in range(start + 4, end - 2, 10):
            ch = int(rng.integers(0, 3))
            sign = rng.choice([-1.0, 1.0])
            sig[k, ch] += sign * rng.uniform(1.15, 1.85)
            if k + 1 < end:
                sig[k + 1, ch] -= sign * rng.uniform(0.45, 0.85)
    elif kind == "drift":
        # Monotonic thermal/mechanical runaway drift across channels
        ramp = np.linspace(0.0, rng.uniform(0.95, 1.45), end - start, dtype=np.float32)
        sig[start:end, 0] += ramp
        sig[start:end, 1] -= 0.7 * ramp
        sig[start:end, 2] += 0.5 * ramp
    elif kind == "flatline":
        # Sensor freeze / stuck-value dropout (zero variance)
        stuck = sig[start].copy()
        sig[start:end] = stuck[None, :]
    elif kind == "pattern_shift":
        # Unexpected temporal pattern: high-frequency chirp / harmonic instability
        # Kept within normal amplitude range so simple amplitude thresholds struggle!
        t_loc = np.arange(end - start, dtype=np.float64) / SAMPLE_RATE_HZ
        f_hi = rng.uniform(12.0, 17.5)
        sig[start:end, 0] = 0.24 * np.sin(2 * np.pi * f_hi * t_loc) * np.sign(np.sin(2 * np.pi * 1.5 * t_loc))
        sig[start:end, 1] = 0.22 * np.cos(2 * np.pi * (f_hi * 1.15) * t_loc)
        sig[start:end, 2] = 1.0 + 0.14 * np.sin(2 * np.pi * (f_hi * 0.85) * t_loc + 0.7)
    else:
        raise ValueError(f"Unknown anomaly kind: {kind}")

    return sig, labels, start, end


def _windowize_session(sig: np.ndarray, sample_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slice a single session into non-leaking windows; label=1 if >=4 samples in window are anomalous."""
    windows = []
    wlabels = []
    for s in range(0, len(sig) - WINDOW_LEN + 1, STRIDE):
        windows.append(sig[s : s + WINDOW_LEN])
        wlabels.append(1 if int(sample_labels[s : s + WINDOW_LEN].sum()) >= 4 else 0)
    return np.asarray(windows, dtype=np.float32), np.asarray(wlabels, dtype=np.int32)


def generate_anomaly_dataset(seed: int = 202602, out_dir: Path | None = None) -> dict[str, Any]:
    """Generate independent normal and anomaly sessions split strictly by session."""
    rng = np.random.default_rng(seed)

    # Normal training sessions (never contain anomalies)
    train_sessions = [_simulate_normal_session(rng, 400) for _ in range(18)]
    train_cat = np.concatenate(train_sessions, axis=0)
    mean = train_cat.mean(axis=0).astype(np.float32)
    std = np.maximum(train_cat.std(axis=0), 1e-4).astype(np.float32)

    train_wins = []
    for s in train_sessions:
        w, _ = _windowize_session(s, np.zeros(len(s), dtype=np.int32))
        train_wins.append(w)
    train_x = np.concatenate(train_wins, axis=0)

    def build_eval_sessions(n_normal: int, n_per_kind: int) -> list[dict[str, Any]]:
        sessions: list[dict[str, Any]] = []
        for idx in range(n_normal):
            sig = _simulate_normal_session(rng, 400)
            lab = np.zeros(len(sig), dtype=np.int32)
            wins, wlab = _windowize_session(sig, lab)
            sessions.append({
                "session_id": f"normal_{idx}",
                "kind": "normal",
                "duration_s": round(len(sig) / SAMPLE_RATE_HZ, 2),
                "windows": wins,
                "labels": wlab,
                "event_start_win": -1,
            })
        for kind in ANOMALY_TYPES:
            for idx in range(n_per_kind):
                base = _simulate_normal_session(rng, 400)
                sig, lab, st, en = _inject_anomaly(base, rng, kind)
                wins, wlab = _windowize_session(sig, lab)
                pos_wins = np.where(wlab == 1)[0]
                sessions.append({
                    "session_id": f"{kind}_{idx}",
                    "kind": kind,
                    "duration_s": round(len(sig) / SAMPLE_RATE_HZ, 2),
                    "windows": wins,
                    "labels": wlab,
                    "event_start_win": int(pos_wins[0]) if len(pos_wins) else -1,
                })
        return sessions

    val_sessions = build_eval_sessions(n_normal=6, n_per_kind=3)
    test_sessions = build_eval_sessions(n_normal=12, n_per_kind=6)

    meta = {
        "seed": seed,
        "provenance": "SYNTHETIC_TABLETOP_BENCHMARK",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_len": WINDOW_LEN,
        "stride": STRIDE,
        "in_dim": IN_DIM,
        "anomaly_types": ANOMALY_TYPES,
        "norm_mean": mean.tolist(),
        "norm_std": std.tolist(),
        "train_windows": int(len(train_x)),
        "val_sessions": len(val_sessions),
        "test_sessions": len(test_sessions),
        "test_normal_duration_s": round(sum(s["duration_s"] for s in test_sessions if s["kind"] == "normal"), 2),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "anomaly_dataset.npz",
            train_x=train_x,
            mean=mean,
            std=std,
            val_x=np.concatenate([s["windows"] for s in val_sessions], axis=0),
            val_y=np.concatenate([s["labels"] for s in val_sessions], axis=0),
            test_x=np.concatenate([s["windows"] for s in test_sessions], axis=0),
            test_y=np.concatenate([s["labels"] for s in test_sessions], axis=0),
        )
        meta["npz_sha256"] = hashlib.sha256((out_dir / "anomaly_dataset.npz").read_bytes()).hexdigest()
        (out_dir / "anomaly_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "meta": meta,
        "mean": mean,
        "std": std,
        "train_x": train_x,
        "val_sessions": val_sessions,
        "test_sessions": test_sessions,
    }


# -------------------- Classical Baselines (Same Inputs & Splits) --------------------

def mad_baseline_scores(train_x: np.ndarray, eval_x: np.ndarray) -> np.ndarray:
    """Robust statistical baseline: training median + MAD z-score peak + flatline variance guard."""
    flat_tr = train_x.reshape(-1, train_x.shape[-1])
    med = np.median(flat_tr, axis=0)
    mad = np.maximum(np.median(np.abs(flat_tr - med), axis=0) * 1.4826, 1e-4)
    z = np.abs(eval_x - med[None, None, :]) / mad[None, None, :]
    peak_z = np.max(z, axis=(1, 2))
    return peak_z.astype(np.float64)


def ewma_cusum_scores(train_x: np.ndarray, eval_x: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """EWMA 1-step residual + two-sided CUSUM baseline (also implemented on-target in C)."""
    mean = train_x.reshape(-1, train_x.shape[-1]).mean(axis=0)
    std = np.maximum(train_x.reshape(-1, train_x.shape[-1]).std(axis=0), 1e-4)
    xn = (eval_x - mean[None, None, :]) / std[None, None, :]
    scores = np.zeros(len(xn), dtype=np.float64)
    for i, w in enumerate(xn):
        ew = w[0].copy()
        res_sq = 0.0
        c_pos = np.zeros(w.shape[1])
        c_neg = np.zeros(w.shape[1])
        max_cusum = 0.0
        for t in range(1, len(w)):
            err = w[t] - ew
            res_sq += float(np.mean(err * err))
            ew = alpha * w[t] + (1.0 - alpha) * ew
            c_pos = np.maximum(0.0, c_pos + err - 0.5)
            c_neg = np.maximum(0.0, c_neg - err - 0.5)
            mc = float(max(np.max(c_pos), np.max(c_neg)))
            if mc > max_cusum:
                max_cusum = mc
        # Also detect flatline via min step-diff energy
        diff_energy = float(np.mean(np.diff(w, axis=0) ** 2))
        flat_pen = 5.0 if diff_energy < 1e-4 else 0.0
        scores[i] = res_sq / max(1, len(w) - 1) + 0.15 * max_cusum + flat_pen
    return scores


def select_val_threshold(val_scores: np.ndarray, val_labels: np.ndarray, target_fpr: float = 0.01) -> float:
    """Select operating threshold strictly on validation data only."""
    normal_scores = val_scores[val_labels == 0]
    anom_scores = val_scores[val_labels == 1]
    q_thr = float(np.quantile(normal_scores, 1.0 - target_fpr))
    # Pick candidate thresholds maximizing F1 subject to FPR <= 0.02 on validation
    best_thr = q_thr
    best_f1 = -1.0
    cands = np.unique(np.concatenate([normal_scores, anom_scores, [q_thr]]))
    for thr in np.quantile(cands, np.linspace(0.5, 0.995, 120)):
        fp = float(np.sum(normal_scores >= thr))
        fpr = fp / max(1, len(normal_scores))
        if fpr > 0.015:
            continue
        tp = float(np.sum(anom_scores >= thr))
        fn = float(np.sum(anom_scores < thr))
        f1 = (2 * tp) / max(1.0, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def evaluate_anomaly_sessions(
    sessions: list[dict[str, Any]],
    all_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute AUROC, AUPRC, event-level recall by type, false alarms per replay hour, and detection delay."""
    all_labels = np.concatenate([s["labels"] for s in sessions], axis=0)
    auroc = float(roc_auc_score(all_labels, all_scores))
    auprc = float(average_precision_score(all_labels, all_scores))

    off = 0
    total_events = 0
    detected_events = 0
    by_kind: dict[str, dict[str, int]] = {k: {"detected": 0, "total": 0} for k in ANOMALY_TYPES}
    false_alarm_windows = 0
    normal_windows = 0
    normal_duration_s = 0.0
    detection_delays_s: list[float] = []

    for s in sessions:
        n_w = len(s["labels"])
        sc = all_scores[off : off + n_w]
        lb = s["labels"]
        off += n_w
        preds = (sc >= threshold).astype(np.int32)

        if s["kind"] == "normal":
            normal_windows += n_w
            false_alarm_windows += int(preds.sum())
            normal_duration_s += float(s["duration_s"])
        else:
            total_events += 1
            by_kind[s["kind"]]["total"] += 1
            pos_idx = np.where((lb == 1) & (preds == 1))[0]
            if len(pos_idx) > 0:
                detected_events += 1
                by_kind[s["kind"]]["detected"] += 1
                delay_wins = int(pos_idx[0]) - int(s["event_start_win"])
                # Window arrival delay = window_len/fs + delay_wins * stride/fs
                delay_s = (WINDOW_LEN + max(0, delay_wins) * STRIDE) / SAMPLE_RATE_HZ
                detection_delays_s.append(delay_s)

    fa_per_hour = (false_alarm_windows / max(1e-6, normal_duration_s)) * 3600.0
    return {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "threshold": round(float(threshold), 5),
        "event_recall": round(detected_events / max(1, total_events), 4),
        "event_recall_count": f"{detected_events}/{total_events}",
        "per_kind_recall": {
            k: f"{v['detected']}/{v['total']}" for k, v in by_kind.items()
        },
        "normal_fpr": round(false_alarm_windows / max(1, normal_windows), 4),
        "false_alarm_windows": f"{false_alarm_windows}/{normal_windows}",
        "normal_replay_duration_s": round(normal_duration_s, 2),
        "false_alarms_per_replay_hour": round(fa_per_hour, 2),
        "mean_window_detection_delay_s": round(float(np.mean(detection_delays_s)), 3) if detection_delays_s else None,
        "duration_uncertainty_note": (
            f"Estimated from {normal_duration_s:.1f}s of synthetic normal bench replay; "
            "not a multi-hour field reliability guarantee."
        ),
    }
