# Copyright 2026 Kai Cianflone.
# SPDX-License-Identifier: Apache-2.0
"""Shared LoomNano-derived PyTorch transformer backbone for embedded tasks.

Uses the exact same building blocks as LoomNano 100K (RMSNorm, RoPE, SwiGLU,
no-bias QKV/O/FFN projections) so trained weights export cleanly into the shared
C runtime (LNEM v1) in either packed INT4 or INT8 precision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LoomConfig:
    task_type: int           # 1=rgb_command, 2=sensor_anomaly, 3=gesture_classifier
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 80
    n_layers: int = 3
    max_ctx: int = 48
    vocab_size: int = 0      # >0 for discrete token tasks
    in_dim: int = 0          # >0 for continuous sensor tasks
    out_dims: tuple[int, ...] = (6,)
    causal: bool = False
    rope_theta: float = 100.0
    dropout: float = 0.05

    @property
    def has_input_stem(self) -> bool:
        return self.in_dim > 0


class LoomBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, causal: bool, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.causal = causal
        self.attn_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.ff_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.attn_norm(x))
            .view(b, t, 3, self.n_heads, d // self.n_heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )

        def rotate(z: torch.Tensor) -> torch.Tensor:
            a, b_half = z.chunk(2, dim=-1)
            return z * cos + torch.cat((-b_half, a), dim=-1) * sin

        attn = F.scaled_dot_product_attention(
            rotate(q),
            rotate(k),
            v,
            attn_mask=attn_mask,
            is_causal=self.causal and attn_mask is None,
        )
        x = x + self.drop(self.out(attn.transpose(1, 2).reshape(b, t, d)))
        g, u = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.down(F.silu(g) * u))


class LoomEmbeddedNet(nn.Module):
    """Task-agnostic tiny LoomNano transformer (~96K–105K params with default 64/4/80/3)."""

    def __init__(self, cfg: LoomConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.has_input_stem:
            self.stem = nn.Linear(cfg.in_dim, cfg.d_model, bias=True)
            self.tokens = None
        else:
            self.tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
            nn.init.normal_(self.tokens.weight, std=0.05)
            self.stem = None

        self.layers = nn.ModuleList(
            [LoomBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.causal, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.heads = nn.ModuleList([nn.Linear(cfg.d_model, od, bias=True) for od in cfg.out_dims])

        hd = cfg.d_model // cfg.n_heads
        freq = cfg.rope_theta ** (-torch.arange(0, hd, 2, dtype=torch.float32) / hd)
        angle = torch.outer(torch.arange(cfg.max_ctx, dtype=torch.float32), freq).repeat(1, 2)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_backbone(self, x_in: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if self.cfg.has_input_stem:
            x = self.stem(x_in)
        else:
            x = self.tokens(x_in)
        b, t, _ = x.shape
        cos = self.cos[:t].to(x.dtype)
        sin = self.sin[:t].to(x.dtype)

        attn_mask = None
        if lengths is not None and not self.cfg.causal:
            # Mask out padded keys beyond each sequence's real length
            pos = torch.arange(t, device=x.device).unsqueeze(0)  # [1, T]
            valid = pos < lengths.unsqueeze(1)                   # [B, T]
            attn_mask = valid.unsqueeze(1).unsqueeze(2)          # [B, 1, 1, T]
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask=attn_mask)
        return x

    def forward(self, x_in: torch.Tensor, lengths: torch.Tensor | None = None) -> list[torch.Tensor]:
        h = self.forward_backbone(x_in, lengths=lengths)
        if self.cfg.task_type == 2:
            # Next-step causal forecasting: apply norm and head at every timestep
            hn = self.norm(h)
            return [self.heads[0](hn)]
        # Classification: mean-pool over valid tokens, then final RMSNorm + heads
        if lengths is not None:
            t = h.shape[1]
            mask = (torch.arange(t, device=h.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / lengths.unsqueeze(1).clamp(min=1).to(h.dtype)
        else:
            pooled = h.mean(dim=1)
        pooled = self.norm(pooled)
        return [head(pooled) for head in self.heads]
