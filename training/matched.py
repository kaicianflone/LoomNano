"""Validate all training records before scoring any of the four selected 10M models."""

import argparse
import json
from pathlib import Path

import compare
import torch
from controls import NAMES


def validate_runs(runs):
    frozen = {}
    expected_source = json.loads(Path(__file__).with_name("sources.json").read_text())
    for name in NAMES:
        directory = runs / name
        log = json.loads((directory / "history.json").read_text())
        history = log["history"]
        best = min(history, key=lambda entry: entry["bpc"])
        if not (
            log["source"] == expected_source
            and log["model"] == name
            and log["steps"] == 5200
            and log["seed"] == 7451
            and log["batch"] == 32
            and log["context"] == 128
            and abs(log["parameters"] / 10034304 - 1) < 0.01
            and [entry["step"] for entry in history] == [1, *range(100, 5201, 100)]
            and best["step"] == log["selected_step"]
            and best["bpc"] == log["best"]
            and len(log["draws_sha256"]) == 64
            and log["sha256"] == compare.digest(directory / "weights.safetensors")
        ):
            raise ValueError(f"Run is incomplete or outside the protocol: {name}")
        frozen[name] = {
            k: log[k]
            for k in (
                "selected_step",
                "best",
                "sha256",
                "parameters",
                "draws_sha256",
                "bf16",
                "device",
                "torch",
            )
        }
    for k in ("draws_sha256", "bf16", "device", "torch"):
        if len({record[k] for record in frozen.values()}) != 1:
            raise ValueError(f"Training records disagree on {k}")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--wiki", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.out.exists():
        parser.error("Run with assertions enabled and choose a fresh output path")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    compare.DEVICE = args.device
    records = validate_runs(args.runs)
    tests = compare.datasets(args.source, args.wiki)
    for name, record in records.items():
        net, _, path = compare.load(name, args.runs / name)
        if (
            compare.digest(path) != record["sha256"]
            or sum(p.numel() for p in net.parameters()) != record["parameters"]
        ):
            raise ValueError("Run changed after selection")
        net.eval().to(args.device)
        for key, windows in tests.items():
            stats, bits, _ = compare.score(name, windows, net, None, True)
            record[key] = dict(
                bpc=stats["bpc"],
                correct=stats["full_correct"],
                targets=stats["scored_tokens"],
            )
        print(name, {key: record[key] for key in tests}, flush=True)
        del net
    with args.out.open("x") as stream:
        json.dump(records, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
