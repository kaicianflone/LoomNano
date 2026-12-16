"""Train a 10M decoder with the 1M tokenizer, split, context and evaluation conventions."""

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch
from controls import NAMES, model
from safetensors.torch import save_file
from text.train_text import SEED, corpus, metrics
from torch.nn import functional as F

SPLIT_HASHES = [
    "d591ecda553580737e22f3101db9a80829f362e74dcfafe04efe5d22ae939ef0",
    "046c347a812ec5eb2b52abb04e29ecd0cc6a923cc0b705b4fd2557a7501715a9",
    "04b565ff50773f3db63f7c1ea38f2e0c81e76f78eee3ed5a36344fd28a48cf9d",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=NAMES, default=NAMES[0])
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, notes = corpus(args.source)
    if [s["sha256"] for s in notes["splits"]] != SPLIT_HASHES:
        raise ValueError("Expected original LoomNano-1M partitions")
    train, dev = [arr.to(device) for arr in data[:2]]
    if args.extra:
        from ten.books import supplemental

        extra, notes["extra"] = supplemental(args.extra, data)
        extra = extra.to(device)
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "sources.json").read_text()
    )
    if not args.extra:
        expected.pop("extra")
    if notes != expected:
        raise ValueError("Source files differ from the recorded editions")
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    net = model(args.model).to(device)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.0006,
        betas=(0.9, 0.95),
        weight_decay=0.08,
        fused=device == "cuda",
    )
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    steps = 5200 if args.extra else 2200
    log = dict(
        source=notes,
        seed=SEED,
        steps=steps,
        batch=32,
        model=args.model,
        context=128,
        parameters=sum(x.numel() for x in net.parameters()),
        bf16=amp,
        torch=torch.__version__,
        python=platform.python_version(),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        history=[],
    )
    print(
        "Beginning",
        log["parameters"],
        "parameters",
        log["device"],
        steps,
        "steps",
        flush=True,
    )
    if abs(log["parameters"] / 10034304 - 1) >= 0.01:
        raise ValueError("Parameter budget exceeded")
    rng = torch.Generator(device=device).manual_seed(SEED)
    offsets = []
    tic = time.monotonic()
    window = torch.arange(129, device=device)

    def draw(arr, n):
        start = torch.randint(0, len(arr) - 128, (n, 1), device=device, generator=rng)
        offsets.append(start)
        return arr[start + window]

    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = (
            0.0006
            * min(step / 150, 1)
            * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        )
        if args.extra:
            primary = 4 if step <= 4200 else 16
            seq = torch.cat([draw(train, primary), draw(extra, 32 - primary)])
        else:
            seq = draw(train, 32)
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
            if not math.isfinite(val["bpc"]):
                raise RuntimeError("Non-finite validation result")
            entry = dict(
                step=step,
                bpc=val["bpc"],
                loss=loss.item(),
                seconds=round(time.monotonic() - tic, 2),
            )
            if val["bpc"] < log.get("best", math.inf):
                log.update(best=val["bpc"], selected_step=step)
                save_file(net.state_dict(), out / "weights.safetensors")
                log["sha256"] = hashlib.sha256(
                    (out / "weights.safetensors").read_bytes()
                ).hexdigest()
            log["history"].append(entry)
            log["peak_allocated_bytes"] = (
                torch.cuda.max_memory_allocated() if device == "cuda" else None
            )
            log["draws_sha256"] = hashlib.sha256(
                torch.cat(offsets).cpu().numpy().tobytes()
            ).hexdigest()
            (out / "history.json").write_text(json.dumps(log, indent=2) + "\n")
            print(entry, flush=True)


if __name__ == "__main__":
    main()
