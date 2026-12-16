"""A 1M decoder trained from scratch on ten stories, with two story-level holdouts."""

import argparse
import hashlib
import json
import math
import re
import time
import unicodedata
from pathlib import Path

import torch
from network import Nano
from safetensors.torch import save_file
from torch.nn import functional as F

SHAPE = (160, 5, 320, 4, 128, 10000.0)
CHARS = ["\n"] + [chr(k) for k in range(32, 127)] + ["<eos>", "<pad>", "<unk>"]
SEED = 7451
SOURCE = "https://www.gutenberg.org/cache/epub/1661/pg1661.txt"


def corpus(path):
    raw = path.read_bytes()
    full = raw.decode("utf-8-sig").replace("\r\n", "\n")
    story = full[
        full.index("I. A SCANDAL IN BOHEMIA\n") : full.index(
            "*** END OF THE PROJECT GUTENBERG"
        )
    ]
    story = story.translate(
        str.maketrans(
            {"“": '"', "”": '"', "’": "'", "‘": "'", "—": "--", "–": "-", "…": "..."}
        )
    )
    story = unicodedata.normalize("NFKD", story).encode("ascii", "ignore").decode()
    starts = [
        0,
        story.index("XI. THE ADVENTURE OF THE BERYL CORONET"),
        story.index("XII. THE ADVENTURE OF THE COPPER BEECHES"),
        len(story),
    ]
    parts = []
    notes = dict(url=SOURCE, raw_sha256=hashlib.sha256(raw).hexdigest(), splits=[])
    for a, b in zip(starts, starts[1:]):
        text = "\n\n".join(
            " ".join(p.split())
            for p in re.split(r"\n\s*\n", story[a:b].strip())
            if p.strip()
        )
        assert "Gutenberg" not in text
        notes["splits"].append(
            dict(characters=len(text), sha256=hashlib.sha256(text.encode()).hexdigest())
        )
        parts.append(torch.tensor([CHARS.index(c) for c in text], dtype=torch.long))
    return parts, notes


@torch.inference_mode()
def metrics(net, seq, hf=False, trace=None):
    # Non-overlapping prediction windows. The last partial block is scored too.
    nll, correct = 0.0, 0
    for a in range(0, len(seq) - 1, 128 * 32):
        sample = seq[a : a + 128 * 32 + 1]
        size = len(sample) - 1
        x = F.pad(sample[:-1], (0, -size % 128), value=97).view(-1, 128)
        z = net(x)
        if hf:
            z = z.logits
        z = z.flatten(0, 1)[:size].float()
        losses = F.cross_entropy(z, sample[1:], reduction="none")
        nll += losses.sum().item()
        if trace is not None:
            trace.extend((losses / math.log(2)).cpu().tolist())
        correct += (z.argmax(-1) == sample[1:]).sum().item()
    return dict(
        bpc=nll / (len(seq) - 1) / math.log(2), correct=int(correct), total=len(seq) - 1
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path("text/run"))
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, notes = corpus(args.source)
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "sources.json").read_text()
    )
    expected.pop("extra")
    if notes != expected:
        raise ValueError("Verify the primary source edition before training")
    train, dev = [arr.to(device) for arr in data[:2]]
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    net = Nano(SHAPE, len(CHARS)).to(device)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.001,
        betas=(0.9, 0.95),
        weight_decay=0.08,
        fused=device == "cuda",
    )
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    steps = 2200
    log = dict(
        source=notes,
        seed=SEED,
        steps=steps,
        batch=32,
        shape=SHAPE,
        parameters=sum(x.numel() for x in net.parameters()),
        bf16=amp,
        torch=torch.__version__,
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        history=[],
    )
    print(log, flush=True)
    tic = time.monotonic()
    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = (
            0.001
            * min(step / 100, 1)
            * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        )
        idx = torch.randint(0, len(train) - 128, (32, 1), device=device) + torch.arange(
            129, device=device
        )
        seq = train[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(
                net(seq[:, :-1]).flatten(0, 1), seq[:, 1:].reshape(-1)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 100 == 0:
            val = metrics(net, dev)
            entry = dict(
                step=step,
                bpc=val["bpc"],
                loss=loss.item(),
                seconds=round(time.monotonic() - tic, 2),
            )
            print(entry, flush=True)
            if val["bpc"] < log.get("best", math.inf):
                log.update(best=val["bpc"], selected_step=step)
                save_file(net.state_dict(), out / "weights.safetensors")
                log["sha256"] = hashlib.sha256(
                    (out / "weights.safetensors").read_bytes()
                ).hexdigest()
            log["history"].append(entry)
            (out / "history.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
