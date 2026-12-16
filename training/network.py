"""Fused training implementation. Exports to standard LlamaForCausalLM weights."""

import torch
from data import VOCAB
from torch import nn
from torch.nn import functional as F

# hidden size, attention heads, feed-forward size, depth, context, RoPE base
SMALL = (64, 4, 80, 3, 32, 100.0)


class Block(nn.Module):
    def __init__(self, d, h, m):
        super().__init__()
        self.h = h
        self.attn_norm = nn.RMSNorm(d, eps=1e-6)
        self.ff_norm = nn.RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.gate_up = nn.Linear(d, 2 * m, bias=False)
        self.down = nn.Linear(m, d, bias=False)

    def forward(self, x, c, s):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.attn_norm(x))
            .view(b, t, 3, self.h, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )

        def rotate(z):
            a, b = z.chunk(2, dim=-1)
            return z * c + torch.cat((-b, a), dim=-1) * s

        attn = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        g, u = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Nano(nn.Module):
    def __init__(self, shape=SMALL, vocab=len(VOCAB)):
        super().__init__()
        d, h, m, l, ctx, theta = shape
        self.tokens = nn.Embedding(vocab, d)
        nn.init.normal_(self.tokens.weight, std=0.05)
        self.layers = nn.ModuleList([Block(d, h, m) for _ in range(l)])
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.head = nn.Linear(d, vocab, bias=False)
        freq = theta ** (-torch.arange(0, d // h, 2, dtype=torch.float32) / (d // h))
        angle = torch.outer(torch.arange(ctx), freq).repeat(1, 2)
        self.register_buffer("c", angle.cos(), persistent=False)
        self.register_buffer("s", angle.sin(), persistent=False)

    def forward(self, ids):
        x = self.tokens(ids)
        dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        )
        c, s = self.c[: ids.shape[1]].to(dtype), self.s[: ids.shape[1]].to(dtype)
        for layer in self.layers:
            x = layer(x, c, s)
        return self.head(self.norm(x))
