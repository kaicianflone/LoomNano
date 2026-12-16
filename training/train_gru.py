"""Size-matched, two-layer GRU control. No test scores in checkpoint selection."""

import argparse
import json
import math
from pathlib import Path

import torch
from controls import Recurrent
from safetensors.torch import save_file
from text.train_text import SEED, corpus, metrics

parser = argparse.ArgumentParser(description="Fit the small recurrent baseline")
parser.add_argument("source", type=Path)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORK = args.out
WORK.mkdir(parents=True, exist_ok=False)

torch.set_num_threads(4)
torch.manual_seed(SEED)
data, notes = corpus(args.source)
expected = json.loads(Path(__file__).with_name("sources.json").read_text())
expected.pop("extra")
if notes != expected:
    raise ValueError("Source mismatch")
train, dev = [x.to(DEVICE) for x in data[:2]]
net = Recurrent(314).to(DEVICE)
opt = torch.optim.AdamW(
    net.parameters(),
    lr=0.001,
    betas=(0.9, 0.95),
    weight_decay=0.08,
    fused=DEVICE == "cuda",
)
history = []
steps = 2200
best = float("inf")
for step in range(1, steps + 1):
    opt.param_groups[0]["lr"] = (
        0.001 * min(step / 100, 1) * (0.55 + 0.45 * math.cos(math.pi * step / steps))
    )
    idx = torch.randint(0, len(train) - 128, (32, 1), device=DEVICE) + torch.arange(
        129, device=DEVICE
    )
    seq = train[idx]
    opt.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(
        net(seq[:, :-1]).flatten(0, 1), seq[:, 1:].reshape(-1)
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    if step == 1 or step % 100 == 0:
        net.eval()
        val = metrics(net, dev)["bpc"]
        net.train()
        history.append([step, val])
        if val < best:
            best, chosen = val, step
            save_file(net.state_dict(), WORK / "gru.safetensors")
        print(step, round(val, 4), flush=True)
(WORK / "training.json").write_text(
    json.dumps(dict(seed=SEED, chosen=chosen, validation=history), indent=2) + "\n"
)
