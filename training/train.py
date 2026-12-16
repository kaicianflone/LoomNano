import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from data import batch
from network import Nano
from safetensors.torch import save_file
from torch.nn import functional as F

SEEDS = [31601, 31602, 31603]


def train(seed, folder, steps=7000):
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(seed)
    net = Nano().to(device)
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.003,
        betas=(0.9, 0.95),
        weight_decay=0.02,
        fused=device == "cuda",
    )

    def transfer(xy):
        return [torch.as_tensor(a, dtype=torch.long, device=device) for a in xy]

    vx, vy = transfer(batch(np.random.default_rng(394), 256, dev=True))
    log = dict(
        seed=seed,
        steps=steps,
        batch=384,
        bf16=amp,
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        parameters=sum(p.numel() for p in net.parameters()),
        history=[],
    )
    best = math.inf
    start = time.monotonic()
    print(log, flush=True)
    for i in range(1, steps + 1):
        opt.param_groups[0]["lr"] = (
            0.003 * min(1, i / 180) * (0.55 + 0.45 * math.cos(math.pi * i / steps))
        )
        x, y = transfer(batch(rng, 384))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(net(x)[:, 9:].flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if i == 1 or i % 250 == 0 or i == steps:
            with torch.no_grad():
                z = net(vx)[:, 9:]
                val = F.cross_entropy(z.flatten(0, 1), vy.flatten()).item()
                exact = (
                    ((z.argmax(-1) == vy) | (vy < 0))
                    .all(-1)
                    .view(6, -1)
                    .sum(1)
                    .tolist()
                )
            if not math.isfinite(val):
                raise RuntimeError("Nonfinite validation loss")
            if val < best:
                best = val
                log.update(best=best, selected_step=i)
                save_file(net.state_dict(), folder / "weights.safetensors")
                log["sha256"] = hashlib.sha256(
                    (folder / "weights.safetensors").read_bytes()
                ).hexdigest()
            log["history"].append(
                dict(
                    step=i,
                    loss=loss.item(),
                    dev=val,
                    correct=exact,
                    seconds=round(time.monotonic() - start, 2),
                )
            )
            (folder / "history.json").write_text(json.dumps(log, indent=2) + "\n")
            print(seed, log["history"][-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(4)
    for seed in args.seeds:
        train(seed, args.out / str(seed))
