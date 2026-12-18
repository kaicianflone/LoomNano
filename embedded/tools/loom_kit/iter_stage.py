# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Single warm iteration host stages (data gen -> train -> val -> INT4 quant/export) for Example B."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .anomaly_task import generate_anomaly_dataset, select_val_threshold
from .model import LoomConfig, LoomEmbeddedNet
from .quant_export import QUANT_INT4_PER_ROW, export_c_array, pack_lnem_model
from .train_all import _eval_torch_anomaly, _state_to_numpy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)

    t0 = time.perf_counter()
    ds = generate_anomaly_dataset(seed=args.seed)
    mean, std = ds["mean"], ds["std"]
    tr_x = ((ds["train_x"] - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    val_x_raw = np.concatenate([s["windows"] for s in ds["val_sessions"]], axis=0)
    val_y = np.concatenate([s["labels"] for s in ds["val_sessions"]], axis=0)
    val_x = ((val_x_raw - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    t1 = time.perf_counter()

    torch.manual_seed(args.seed)
    cfg = LoomConfig(
        task_type=2, d_model=64, n_heads=4, d_ff=80, n_layers=3,
        max_ctx=32, vocab_size=0, in_dim=3, out_dims=(3,), causal=True, rope_theta=100.0,
    )
    net = LoomEmbeddedNet(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.02)
    for _ in range(args.epochs):
        net.train()
        perm = torch.randperm(len(tr_x))
        for j in range(0, len(tr_x), 64):
            bx = torch.as_tensor(tr_x[perm[j : j + 64].numpy()])
            pred = net(bx)[0]
            loss = F.mse_loss(pred[:, :-1, :], bx[:, 1:, :])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    t2 = time.perf_counter()

    val_sc = _eval_torch_anomaly(net, val_x, "cpu")
    thr = select_val_threshold(val_sc, val_y)
    t3 = time.perf_counter()

    cfg_d = {
        "task_type": 2, "d_model": 64, "n_heads": 4, "d_ff": 80, "n_layers": 3,
        "max_ctx": 32, "vocab_size": 0, "in_dim": 3, "out_dims": [3],
        "causal": True, "rope_theta": 100.0,
    }
    blob = pack_lnem_model(_state_to_numpy(net), cfg_d, QUANT_INT4_PER_ROW, thr, norm_mean=mean, norm_std=std)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "iter_anomaly_int4.lnem").write_bytes(blob)
    export_c_array(blob, "w_anomaly_int4", args.out_dir / "w_iter.h", args.out_dir / "w_iter.c")
    t4 = time.perf_counter()

    print(json.dumps({
        "data_gen_s": round(t1 - t0, 3),
        "train_s": round(t2 - t1, 3),
        "validate_s": round(t3 - t2, 3),
        "quant_export_s": round(t4 - t3, 3),
        "blob_bytes": len(blob),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
