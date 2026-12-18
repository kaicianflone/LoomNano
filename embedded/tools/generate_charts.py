#!/usr/bin/env python3
# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Generate benchmark visualizations directly from raw measured JSON receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks-dir", type=Path, required=True)
    args = ap.parse_args()

    bdir = args.benchmarks_dir
    host = json.loads((bdir / "host_training_eval_summary.json").read_text())
    hw = json.loads((bdir / "silicon_benchmarks_raw.json").read_text())
    it = json.loads((bdir / "iteration_speed.json").read_text())

    out_dir = bdir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. RP2350 Silicon Latency Comparison (p50 / p95 ms at Stock 150 MHz)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    specs = [
        ("rgb", "Example A: RGB Commands\n(Stock 150 MHz, ms/cmd)", [
            ("Grammar\n(C)", "grammar_baseline"),
            ("INT4\nSIMD 2C", "int4_simd_2c"),
            ("INT8\nSIMD 2C", "int8_simd_2c"),
            ("INT4\nSIMD 1C", "int4_simd_1c"),
            ("INT4\nScalar 1C", "int4_scalar_1c"),
        ]),
        ("anomaly", "Example B: Sensor Anomaly\n(Stock 150 MHz, ms/window)", [
            ("EWMA/CUSUM\n(C)", "ewma_baseline"),
            ("INT4\nSIMD 2C", "int4_simd_2c"),
            ("INT8\nSIMD 2C", "int8_simd_2c"),
            ("INT4\nSIMD 1C", "int4_simd_1c"),
            ("INT4\nScalar 1C", "int4_scalar_1c"),
        ]),
        ("gesture", "Example C: Gesture Controller\n(Stock 150 MHz, ms/window)", [
            ("Rules\n(C)", "rules_baseline"),
            ("INT4\nSIMD 2C", "int4_simd_2c"),
            ("INT8\nSIMD 2C", "int8_simd_2c"),
            ("INT4\nSIMD 1C", "int4_simd_1c"),
            ("INT4\nScalar 1C", "int4_scalar_1c"),
        ]),
    ]
    colors = ["#64748b", "#0ea5e9", "#6366f1", "#14b8a6", "#f59e0b"]
    for ax, (ex_key, title, items) in zip(axes, specs):
        b150 = hw[ex_key]["benches_150mhz"]
        labels = [lbl for lbl, _ in items]
        p50s = [b150[k]["device"]["p50_us"] / 1000.0 for _, k in items]
        p95s = [b150[k]["device"]["p95_us"] / 1000.0 for _, k in items]
        x = np.arange(len(labels))
        bars = ax.bar(x, p50s, color=colors, width=0.58, label="p50 (ms)")
        ax.errorbar(x, p50s, yerr=[np.zeros(len(p50s)), np.maximum(0, np.array(p95s) - np.array(p50s))],
                    fmt="none", ecolor="#0f172a", elinewidth=1.4, capsize=4, label="p95 upper")
        for bar, v in zip(bars, p50s):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(p95s) * 0.03, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Kernel latency (ms)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("LoomNano Embedded Starter Kit — Physical RP2350 Silicon Latency (Stock 150 MHz)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "silicon_latency_150mhz.png")
    plt.close(fig)

    # 2. Quality Comparison vs Conventional Baselines (Separate Panels — Never Mixed Definitions!)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)

    # Panel A: RGB Manual Challenge Exact Match (%)
    rgb = host["rgb"]
    a_labels = ["Grammar", "TF-IDF\nLogReg", "1D-CNN\n(FP32)", "LoomNano\nFP32", "LoomNano\nINT8 (C)", "LoomNano\nINT4 (C)"]
    a_vals = [
        rgb["baselines"]["deterministic_grammar"]["challenge"]["supported_exact_match"] * 100,
        rgb["baselines"]["tfidf_logreg"]["challenge"]["supported_exact_match"] * 100,
        rgb["baselines"]["compact_1d_cnn"]["challenge"]["supported_exact_match"] * 100,
        rgb["loomnano_seeds"][0]["challenge_fp32"]["supported_exact_match"] * 100,
        rgb["loomnano_quantized"]["int8"]["challenge_host_c"]["supported_exact_match"] * 100,
        rgb["loomnano_quantized"]["int4"]["challenge_host_c"]["supported_exact_match"] * 100,
    ]
    axes[0].bar(a_labels, a_vals, color=["#64748b", "#94a3b8", "#f59e0b", "#6366f1", "#3b82f6", "#0ea5e9"])
    axes[0].axhline(95.0, ls="--", color="#dc2626", lw=1, label="95% target")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Supported Exact Match (%)")
    axes[0].set_title("Example A: Manual Challenge Set\n(Exact Intent + Slot)", fontsize=9.5, fontweight="bold")
    axes[0].tick_params(axis="x", labelsize=7.5)
    axes[0].legend(fontsize=7.5)

    # Panel B: Anomaly AUROC (%)
    an = host["anomaly"]
    b_labels = ["MAD\nStat", "EWMA+\nCUSUM", "GRU\n(FP32)", "LoomNano\nFP32", "LoomNano\nINT8 (C)", "LoomNano\nINT4 (C)"]
    b_vals = [
        an["baselines"]["mad_stat_threshold"]["auroc"] * 100,
        an["baselines"]["ewma_cusum"]["auroc"] * 100,
        an["baselines"]["compact_gru"]["test"]["auroc"] * 100,
        an["loomnano_seeds"][0]["test_fp32"]["auroc"] * 100,
        an["loomnano_quantized"]["int8"]["test_host_c"]["auroc"] * 100,
        an["loomnano_quantized"]["int4"]["test_host_c"]["auroc"] * 100,
    ]
    axes[1].bar(b_labels, b_vals, color=["#64748b", "#94a3b8", "#f59e0b", "#6366f1", "#3b82f6", "#0ea5e9"])
    axes[1].set_ylim(50, 105)
    axes[1].set_ylabel("Window AUROC (%)")
    axes[1].set_title("Example B: Held-Out Anomaly Sessions\n(Synthetic Bench AUROC)", fontsize=9.5, fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=7.5)

    # Panel C: Gesture Macro-F1 (%)
    ge = host["gesture"]
    c_labels = ["Thresh\nRules", "Random\nForest", "1D-CNN\n(FP32)", "LoomNano\nFP32", "LoomNano\nINT8 (C)", "LoomNano\nINT4 (C)"]
    c_vals = [
        ge["baselines"]["threshold_rules"]["macro_f1"] * 100,
        ge["baselines"]["random_forest_18feat"]["test"]["macro_f1"] * 100,
        ge["baselines"]["compact_1d_cnn"]["test"]["macro_f1"] * 100,
        ge["loomnano_seeds"][0]["test_fp32"]["macro_f1"] * 100,
        ge["loomnano_quantized"]["int8"]["test_host_c"]["macro_f1"] * 100,
        ge["loomnano_quantized"]["int4"]["test_host_c"]["macro_f1"] * 100,
    ]
    axes[2].bar(c_labels, c_vals, color=["#64748b", "#94a3b8", "#f59e0b", "#6366f1", "#3b82f6", "#0ea5e9"])
    axes[2].axhline(90.0, ls="--", color="#dc2626", lw=1, label="90% target")
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Macro-F1 (%)")
    axes[2].set_title("Example C: Held-Out Gesture Sessions\n(5-Class Macro-F1)", fontsize=9.5, fontweight="bold")
    axes[2].tick_params(axis="x", labelsize=7.5)
    axes[2].legend(fontsize=7.5)

    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Quality vs. Conventional & Compact Neural Baselines (Identical Frozen Splits)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "quality_vs_baselines.png")
    plt.close(fig)

    # 3. Warm Developer Iteration Breakdown (Median seconds across 3 runs)
    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=150)
    st_keys = ["data_gen_s", "train_s", "validate_s", "quant_export_s", "firmware_build_s", "flash_s", "first_decision_s"]
    st_lbls = ["Data Gen", "Train (CPU)", "Validate", "Quant/Export", "Pico Build", "UF2 Flash", "1st Decision"]
    meds = [it["summary"][k]["median_s"] for k in st_keys]
    mins = [it["summary"][k]["min_s"] for k in st_keys]
    maxs = [it["summary"][k]["max_s"] for k in st_keys]
    y = np.arange(len(st_lbls))
    ax.barh(y, meds, color="#0ea5e9", height=0.58)
    ax.errorbar(meds, y, xerr=[np.array(meds) - np.array(mins), np.array(maxs) - np.array(meds)],
                fmt="none", ecolor="#0f172a", capsize=4)
    for yi, m in zip(y, meds):
        ax.text(m + max(maxs) * 0.02, yi, f"{m:.2f} s", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(st_lbls)
    ax.invert_yaxis()
    ax.set_xlabel("Median elapsed seconds (3 warm cycles, error bars = min..max)")
    ax.set_title(f"Warm Developer Iteration Breakdown — Total Median {it['summary']['total_s']['median_s']:.2f} s", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "iteration_speed_breakdown.png")
    plt.close(fig)

    print(f"Generated 3 charts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
