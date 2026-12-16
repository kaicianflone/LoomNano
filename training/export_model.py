"""Convert fused training weights into a stock Transformers checkpoint and tokenizer."""

import hashlib
import json
from pathlib import Path

from data import VOCAB
from network import SMALL
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def tokenizer(vocab):
    obj = Tokenizer(
        models.WordLevel({ch: i for i, ch in enumerate(vocab)}, unk_token="<unk>")
    )
    obj.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    obj.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=obj,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<pad>",
        clean_up_tokenization_spaces=False,
        model_input_names=["input_ids", "attention_mask"],
    )


def convert(src, folder, shape=SMALL, vocab=VOCAB):
    d, h, m, l, ctx, base = shape
    state = load_file(src)
    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=d,
        num_hidden_layers=l,
        num_attention_heads=h,
        intermediate_size=m,
        num_key_value_heads=h,
        bos_token_id=None,
        eos_token_id=vocab.index("<eos>"),
        pad_token_id=vocab.index("<pad>"),
        max_position_embeddings=ctx,
        rms_norm_eps=1e-6,
        rope_theta=base,
        tie_word_embeddings=False,
    )
    hf = LlamaForCausalLM(cfg).eval()
    out = {
        "model.embed_tokens.weight": state["tokens.weight"],
        "lm_head.weight": state["head.weight"],
        "model.norm.weight": state["norm.weight"],
    }
    for i in range(l):
        p = f"layers.{i}."

        def add(key, w):
            out["model." + p + key + ".weight"] = w.contiguous()

        add("input_layernorm", state[p + "attn_norm.weight"])
        add("post_attention_layernorm", state[p + "ff_norm.weight"])
        for n, w in zip("qkv", state[p + "qkv.weight"].chunk(3)):
            add("self_attn." + n + "_proj", w)
        add("self_attn.o_proj", state[p + "out.weight"])
        for n, w in zip(("gate", "up"), state[p + "gate_up.weight"].chunk(2)):
            add("mlp." + n + "_proj", w)
        add("mlp.down_proj", state[p + "down.weight"])
    hf.load_state_dict(out, strict=True)
    hf.generation_config.max_new_tokens = 9 if vocab == VOCAB else 64
    hf.save_pretrained(folder, safe_serialization=True)
    tok = tokenizer(vocab)
    tok.model_max_length = ctx
    tok.save_pretrained(folder)
    return hf, tok


def select(runs, seeds):
    logs = [json.loads((runs / str(s) / "history.json").read_text()) for s in seeds]
    for log in logs:
        assert log["history"][-1]["step"] == log["steps"]
        path = runs / str(log["seed"]) / "weights.safetensors"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == log["sha256"]
        assert min(x["dev"] for x in log["history"]) == log["best"]
    best = min(logs, key=lambda x: x["best"])
    return {key: best[key] for key in ("seed", "best", "selected_step", "sha256")}


def main():
    import argparse

    from controls import SHAPE as LARGE
    from text.train_text import CHARS, SHAPE

    from train import SEEDS

    p = argparse.ArgumentParser(
        description="Export training weights for local Transformers inference."
    )
    p.add_argument("size", choices=["100K", "1M", "10M"])
    p.add_argument(
        "run",
        type=Path,
        help="A text run directory, or the parent of all three refined digit seeds",
    )
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.size == "100K":
        selected = select(a.run, SEEDS)
        folder = a.run / str(selected["seed"])
        shape, vocab = SMALL, VOCAB
    else:
        folder = a.run
        shape, vocab = (SHAPE if a.size == "1M" else LARGE), CHARS
    info = json.loads((folder / "history.json").read_text())
    if info["history"][-1]["step"] != info["steps"]:
        raise ValueError("Incomplete run")
    src = folder / "weights.safetensors"
    if hashlib.sha256(src.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    a.output.mkdir(exist_ok=False, parents=True)
    convert(src, a.output, shape, vocab)
    print("Exported", a.size, "from", folder, "step", info["selected_step"])


if __name__ == "__main__":
    main()
