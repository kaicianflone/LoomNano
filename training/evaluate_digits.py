"""Reproduce the 114,597-prompt FP32 digit evaluation offline."""

import os

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("digit-results.json"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.out.exists():
        parser.error("Refusing to overwrite an existing result file")
    root = args.model.resolve()
    import numpy as np
    import torch
    from data import PAD, SYMBOLS
    from digit_cases import suite
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    groups, x, y = suite(confirm=True)
    if sum(groups.values()) != 114597:
        raise AssertionError("Unexpected test population")
    tok = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    net = (
        AutoModelForCausalLM.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        .float()
        .eval()
        .to(args.device)
    )
    if net.config.vocab_size != 19:
        raise ValueError("This evaluation is for LoomNano-100K")
    prompts = [SYMBOLS[row[0] - 10] + "".join(map(str, row[1:9])) + "=" for row in x]
    ids = tok(prompts, return_tensors="pt").input_ids
    np.testing.assert_array_equal(ids.numpy(), x)
    ok = []
    for offset in range(0, len(ids), args.batch_size):
        batch = ids[offset : offset + args.batch_size].to(args.device)
        with torch.inference_mode():
            result = (
                net.generate(
                    batch,
                    attention_mask=torch.ones_like(batch),
                    do_sample=False,
                    max_new_tokens=9,
                )[:, 10:]
                .cpu()
                .numpy()
            )
        gold = np.where(
            y[offset : offset + len(batch)] < 0, PAD, y[offset : offset + len(batch)]
        )
        correct = (result == gold[:, : result.shape[1]]).all(1) & (
            gold[:, result.shape[1] :] == PAD
        ).all(1)
        ok.extend(correct.tolist())
        if offset % 8192 == 0:
            print("Checked", offset + len(batch), "/", len(ids), flush=True)
    start = 0
    scores = {}
    for name, n in groups.items():
        scores[name] = {"correct": sum(ok[start : start + n]), "total": n}
        start += n
    record = {
        "model_sha256": __import__("hashlib")
        .sha256((root / "model.safetensors").read_bytes())
        .hexdigest(),
        "dtype": "float32",
        "device": args.device,
        "groups": scores,
        "correct": sum(ok),
        "total": len(ok),
        "failures": [prompts[i] for i, v in enumerate(ok) if not v],
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        "Exact answers including stop/padding:", record["correct"], "/", record["total"]
    )
    if record["correct"] != record["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
