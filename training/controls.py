"""Size controls for the expanded Doyle experiment."""

import torch
from network import Nano
from torch import nn
from torch.nn import functional as F

SHAPE = (384, 6, 928, 6, 128, 10000.0)
NAMES = ("LoomNano-10M", "GPT-style", "Parallel-RoPE", "GRU-10M")


class ControlBlock(nn.Module):
    def __init__(self, parallel):
        super().__init__()
        self.parallel = parallel
        d = 384
        m = 1408 if parallel else 1376
        self.pre = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, m), nn.GELU(), nn.Linear(m, d)
        )

    def forward(self, x, c, s):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.pre(x)).view(b, t, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind()
        )
        if self.parallel:

            def rot(z):
                a, b = z.chunk(2, dim=-1)
                return z * c + torch.cat((-b, a), dim=-1) * s

            q, k = rot(q), rot(k)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        return y + self.ff(x if self.parallel else y)


class Control(Nano):
    def __init__(self, parallel):
        super().__init__(SHAPE, 99)
        self.pos = None if parallel else nn.Parameter(torch.randn(128, 384) * 0.05)
        self.layers = nn.ModuleList([ControlBlock(parallel) for _ in range(6)])
        self.norm = nn.LayerNorm(384)

    def forward(self, ids):
        x = self.tokens(ids)
        if self.pos is not None:
            x = x + self.pos[: ids.size(1)]
        dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        )
        c, s = self.c[: ids.size(1)].to(dtype), self.s[: ids.size(1)].to(dtype)
        for layer in self.layers:
            x = layer(x, c, s)
        return self.head(self.norm(x))


class Recurrent(nn.Module):
    def __init__(self, width=1028):
        super().__init__()
        self.inp = nn.Embedding(99, 128)
        self.gru = nn.GRU(128, width, num_layers=2, batch_first=True)
        self.head = nn.Linear(width, 99)

    def forward(self, x):
        return self.head(self.gru(self.inp(x))[0])


def model(name):
    if name == NAMES[0]:
        return Nano(SHAPE, 99)
    if name == NAMES[3]:
        return Recurrent()
    if name not in NAMES:
        raise ValueError(name)
    return Control(name == NAMES[2])
