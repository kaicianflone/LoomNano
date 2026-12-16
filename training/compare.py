"""Evaluate character and subword models on the same local passages. No network calls."""

import argparse
import gc
import hashlib
import json
import math
import os
import unicodedata
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
)
import numpy as np
import torch
from controls import NAMES, Recurrent, model
from network import Nano
from safetensors.torch import load_file
from text.train_text import CHARS, SHAPE, corpus
from transformers import AutoModelForCausalLM, AutoTokenizer

REFERENCE = json.loads(Path(__file__).with_name("published.json").read_text())
EXTERNAL = {row["name"]: row["origin"] for row in REFERENCE["models"] if row["origin"]}
DEVICE = "cpu"


def wiki_windows(path):
    import pyarrow as pa

    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    else:
        with pa.memory_map(str(path), "r") as f:
            rows = pa.ipc.open_stream(f).read_all()["text"].to_pylist()
    raw = "".join(rows).replace("\r\n", "\n")
    ascii_text = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode()
    ascii_text = "".join(c for c in ascii_text if c == "\n" or 32 <= ord(c) <= 126)
    # Equally spaced complete windows throughout the test split, with no overlap.
    # The last short sample makes the denominator identical to story XII.
    offsets = [i * (len(ascii_text) - 129) // 414 for i in range(415)]
    assert min(b - a for a, b in zip(offsets, offsets[1:])) >= 129
    return [ascii_text[a : a + (129 if i < 414 else 39)] for i, a in enumerate(offsets)]


def datasets(path, wiki):
    data, notes = corpus(path)
    source = json.loads(Path(__file__).with_name("sources.json").read_text())
    source.pop("extra")
    if source != notes:
        raise ValueError("Wrong primary source or partitions")
    story = "".join(CHARS[i] for i in data[2].tolist())
    tests = {"holmes": [story[i : i + 129] for i in range(0, len(story) - 1, 128)]}
    if wiki:
        tests["wiki"] = wiki_windows(wiki)
    for group, windows in tests.items():
        sha = hashlib.sha256(
            json.dumps(windows, separators=(",", ":")).encode()
        ).hexdigest()
        if sha != REFERENCE["sets"][group]["sha256"]:
            raise ValueError(f"Unexpected {group} windows")
    return tests


def load(name, folder):
    if (folder / "config.json").is_file():
        if name in EXTERNAL:
            expected = next(row for row in REFERENCE["models"] if row["name"] == name)
            if digest(folder / "model.safetensors") != expected["sha256"]:
                raise ValueError("External checkpoint differs from published.json")
        opts = dict(local_files_only=True, trust_remote_code=False)
        net = AutoModelForCausalLM.from_pretrained(
            folder, torch_dtype=torch.float32, use_safetensors=True, **opts
        )
        tok = AutoTokenizer.from_pretrained(folder, **opts)
        return net, tok, folder / "model.safetensors"
    if name == "GRU-1M":
        net, path = Recurrent(314), folder / "gru.safetensors"
    else:
        net = Nano(SHAPE, len(CHARS)) if name == "LoomNano-1M" else model(name)
        path = folder / "weights.safetensors"
        log = json.loads((folder / "history.json").read_text())
        if log.get("model", name) != name or log["sha256"] != digest(path):
            raise ValueError("Run provenance mismatch")
        if (
            log["history"][-1]["step"] != log["steps"]
            or log["selected_step"]
            != min(log["history"], key=lambda x: x["bpc"])["step"]
        ):
            raise ValueError("Incomplete or incorrectly selected run")
    net.load_state_dict(load_file(path))
    return net, None, path


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@torch.inference_mode()
def score(name, windows, net, tok, bpc_only=False):
    char = name not in EXTERNAL

    def encode(s):
        ids = (
            tok.encode(s, add_special_tokens=False)
            if tok
            else [CHARS.index(c) for c in s]
        )
        assert decode(ids) == s and (not char or len(s) == len(ids))
        return ids

    def decode(ids):
        return (
            tok.decode(
                ids, clean_up_tokenization_spaces=False, skip_special_tokens=False
            )
            if tok
            else "".join(CHARS[i] for i in ids)
        )

    def logits(x):
        return net(x, use_cache=False).logits if tok else net(x)

    def batchify(rows):
        lens = torch.tensor(list(map(len, rows)), device=DEVICE)
        x = torch.tensor(
            [s + [0] * (max(map(len, rows)) - len(s)) for s in rows], device=DEVICE
        )
        return x, lens

    batch = 8 if name.startswith("Qwen") else 16
    bits = []
    tokens = correct = 0
    # Conditioning and target strings are encoded separately so a token can
    # never contain part of both. Right padding occurs after scored positions.
    for a in range(0, len(windows), batch):
        rows = []
        for text in windows[a : a + batch]:
            prompt = encode(text[0])
            assert len(prompt) == 1
            rows.append(prompt + encode(text[1:]))
        x, lens = batchify(rows)
        pred = logits(x[:, :-1])
        ids = x[:, 1:]
        losses = torch.nn.functional.cross_entropy(
            pred.transpose(1, 2), ids, reduction="none"
        )
        mask = torch.arange(ids.size(1), device=DEVICE)[None, :] < lens[:, None] - 1
        bits.extend(((losses.double() * mask).sum(1) / math.log(2)).tolist())
        tokens += mask.sum().item()
        if char:
            correct += ((pred.argmax(-1) == ids) & mask).sum().item()
        del pred, losses
    if bpc_only:
        total = sum(len(s) - 1 for s in windows)
        assert total == 53030
        stats = dict(bpc=sum(bits) / total, scored_tokens=tokens)
        if char:
            assert tokens == total
            stats["full_correct"] = correct
        return stats, np.array(bits), None
    # Identical 64-character prompts for all systems. Greedy decoding operates
    # on native tokens and comparisons operate on the resulting raw characters.
    prompts = [w for w in windows if len(w) >= 72]
    hits = []
    for a in range(0, len(prompts), batch):
        group = prompts[a : a + batch]
        context = [encode(w[:64]) for w in group]
        continuations = [[] for w in group]
        active = list(range(len(group)))
        for step in range(8):
            if not active:
                break
            x, lens = batchify([context[i] + continuations[i] for i in active])
            scores = logits(x)
            picks = (
                scores[torch.arange(len(active), device=DEVICE), lens - 1]
                .argmax(-1)
                .tolist()
            )
            del scores
            remaining = []
            for i, pick in zip(active, picks):
                if (tok and pick in tok.all_special_ids) or (not tok and pick >= 96):
                    continue
                continuations[i].append(pick)
                if len(decode(continuations[i])) < 8:
                    remaining.append(i)
            active = remaining
        for w, ids in zip(group, continuations):
            s = decode(ids)
            hits.append([int(s[:n] == w[64 : 64 + n]) for n in (1, 8)])
    total = sum(len(s) - 1 for s in windows)
    assert len(hits) == 414 and len(bits) == 415 and total == 53030
    stats = dict(
        bpc=sum(bits) / total,
        scored_tokens=tokens,
        prompts=len(hits),
        next=sum(h[0] for h in hits),
        exact8=sum(h[1] for h in hits),
    )
    if char:
        stats["full_correct"] = correct
        assert tokens == total
    return stats, np.array(bits), np.array(hits)


def prompt_pairs(windows):
    pairs = []
    for text in windows:
        if len(text) != 129:
            continue
        # End exactly 64 context characters just before a space between letters.
        for i in range(64, 121):
            if text[i - 1].isalpha() and text[i] == " " and text[i + 1].isalpha():
                pairs.append((text[i - 64 : i], text[i : i + 9]))
                break
    return pairs


@torch.inference_mode()
def complete(pairs, net, tok):
    answers = []
    for start in range(0, len(pairs), 32):
        batch = pairs[start : start + 32]
        if tok is None:
            x = torch.tensor(
                [[CHARS.index(c) for c in text] for text, _ in batch], device=DEVICE
            )
            for _ in range(9):
                x = torch.cat([x, net(x)[:, -1].argmax(-1, keepdim=True)], dim=1)
            answers.extend("".join(CHARS[i] for i in seq) for seq in x[:, 64:].tolist())
        else:
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            inp = tok(
                [text for text, _ in batch],
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to(DEVICE)
            assert tok.batch_decode(
                inp.input_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ) == [text for text, _ in batch]
            generated = net.generate(
                **inp,
                do_sample=False,
                max_new_tokens=9,
                pad_token_id=tok.pad_token_id,
                return_dict_in_generate=False,
                use_cache=True,
            )
            answers.extend(
                tok.batch_decode(
                    generated[:, inp.input_ids.shape[1] :],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
    assert len(answers) == len(pairs)
    return dict(
        prompts=len(pairs),
        exact=sum(s[:9] == ref for s, (_, ref) in zip(answers, pairs)),
    )


def evaluate(name, folder, tests, bpc_only=False):
    net, tok, path = load(name, folder)
    net.eval().to(DEVICE)
    record = dict(
        name=name,
        parameters=sum(p.numel() for p in net.parameters()),
        sha256=digest(path),
    )
    for key, windows in tests.items():
        stats, bits, hits = score(name, windows, net, tok, bpc_only)
        if not bpc_only:
            stats["boundary"] = complete(prompt_pairs(windows), net, tok)
        record[key] = stats
    return record


def main():
    global DEVICE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--wiki",
        type=Path,
        help="Optional local WikiText-2 raw test Arrow or parquet file",
    )
    p.add_argument(
        "--run", nargs=2, action="append", metavar=("NAME", "FOLDER"), required=True
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--bpc-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        p.error("Run without Python optimization to keep checks enabled")
    if args.out.exists():
        p.error("Output already exists")
    DEVICE = args.device
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    tests = datasets(args.source, args.wiki)
    records = []
    for name, folder in args.run:
        if name not in {*NAMES, "LoomNano-1M", "GRU-1M", *EXTERNAL}:
            p.error("Unknown model name")
        row = evaluate(name, Path(folder), tests, args.bpc_only)
        print(json.dumps(row), flush=True)
        records.append(row)
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    with args.out.open("x") as output:
        json.dump(
            {"sets": {k: REFERENCE["sets"][k] for k in tests}, "models": records},
            output,
            indent=2,
        )
        output.write("\n")


if __name__ == "__main__":
    main()
