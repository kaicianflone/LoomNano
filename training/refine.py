"""Continue the three runs with extra carry/borrow practice, still training in floating point."""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from data import EOS, PAD, batch, bucket, digits
from network import Nano
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from train import SEEDS


def boundary(rng, n, op, dev=False):
    keep = []
    while len(keep) < n:
        count = n * (30 if dev else 3)
        a = rng.integers(10000, size=count)
        base = 10 ** rng.integers(1, 5, size=count)
        target = rng.integers(0, 10000, size=count) // base * base
        offset = rng.choice([0, 0, 0, -1, 1, -2, 2], size=count)
        if op == 0:
            b = (target + offset - a) % 10000
        else:
            b = a
            a = (target + offset) % 10000
        ids = a * 10000 + b
        h = bucket(ids)
        keep.extend(ids[((h >= 90) & (h < 95)) if dev else h < 90].tolist())
    ids = np.asarray(keep[:n])
    a, b = np.divmod(ids, 10000)
    width = 5 - op
    z = a + b if op == 0 else (a - b) % 10000
    y = np.full((n, 9), -100, dtype=np.int64)
    y[:, :width] = digits(z, width)
    y[:, width] = EOS
    x = np.column_stack(
        [
            np.full(n, op + 10),
            digits(ids, 8),
            np.full(n, 15),
            np.where(y[:, :8] < 0, PAD, y[:, :8]),
        ]
    )
    return x, y


def mixed(rng, dev, device):
    n = 256 if dev else 48
    pieces = [
        batch(rng, 256 if dev else 288, dev),
        boundary(rng, n, 0, dev),
        boundary(rng, n, 1, dev),
    ]
    return [torch.as_tensor(np.vstack(p), device=device) for p in zip(*pieces)]


def refine(seed):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = Path("refined") / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    src = Path("runs") / str(seed) / "weights.safetensors"
    torch.manual_seed(seed + 1000)
    rng = np.random.default_rng(seed + 1000)
    model = Nano().to(device)
    model.load_state_dict(load_file(src))
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.0006,
        betas=(0.9, 0.95),
        weight_decay=0.02,
        fused=device == "cuda",
    )
    vx, vy = mixed(np.random.default_rng(394), True, device)
    log = dict(
        seed=seed,
        continuation_seed=seed + 1000,
        steps=2500,
        batch=384,
        history=[],
        initial=hashlib.sha256(src.read_bytes()).hexdigest(),
        bf16=amp,
    )
    start = time.monotonic()
    for i in range(1, 2501):
        x, y = mixed(rng, False, device)
        opt.param_groups[0]["lr"] = (
            0.0006 * min(1, i / 75) * (0.55 + 0.45 * math.cos(math.pi * i / 2500))
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(model(x)[:, 9:].flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i % 250 == 0 or i == 1:
            with torch.no_grad():
                z = model(vx)[:, 9:]
                v = F.cross_entropy(z.flatten(0, 1), vy.flatten()).item()
                c = (
                    ((z.argmax(-1) == vy) | (vy < 0))
                    .all(-1)
                    .view(8, -1)
                    .sum(1)
                    .tolist()
                )
            if not math.isfinite(v):
                raise RuntimeError("Nonfinite validation loss")
            if v < log.get("best", math.inf):
                log.update(best=v, selected_step=i)
                save_file(model.state_dict(), folder / "weights.safetensors")
                log["sha256"] = hashlib.sha256(
                    (folder / "weights.safetensors").read_bytes()
                ).hexdigest()
            log["history"].append(
                dict(
                    step=i, dev=v, correct=c, seconds=round(time.monotonic() - start, 2)
                )
            )
            print(seed, log["history"][-1], flush=True)
            (folder / "history.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    for seed in SEEDS:
        refine(seed)
