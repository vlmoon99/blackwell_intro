"""Lesson 28: a tiny decoder-only GPT, built like Qwen3 in miniature (RMSNorm, RoPE, SwiGLU, pre-norm).

Byte-level: the vocabulary is the 256 possible bytes, so there is no tokenizer to download or train.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab: int = 256          # bytes
    d: int = 768              # hidden size
    layers: int = 8
    heads: int = 12           # head_dim = d / heads = 64
    ffn: int = 2048           # SwiGLU inner size (3 matrices of d x ffn)
    seq: int = 512            # context length
    rope_theta: float = 10000.0

    def as_dict(self):
        return asdict(self)


SIZES = {  # name -> config. "base" is the main run; the others are for the scaling peek and smoke tests.
    "tiny": GPTConfig(d=256, layers=4, heads=4, ffn=688),        # ~3 M
    "small": GPTConfig(d=512, layers=6, heads=8, ffn=1376),      # ~19 M
    "base": GPTConfig(d=768, layers=8, heads=12, ffn=2048),      # ~57 M
    "large": GPTConfig(d=1024, layers=12, heads=16, ffn=2752),   # ~152 M
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


def rope_tables(seq, head_dim, theta, device):
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(seq, device=device).float(), inv)       # [seq, head_dim/2]
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: [B, H, T, hd]. Rotate pairs (first half, second half), as Qwen/Llama do."""
    T = x.shape[2]
    c, s = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c = c
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)
        self.gate_up = nn.Linear(c.d, 2 * c.ffn, bias=False)
        self.down = nn.Linear(c.ffn, c.d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        h, hd = self.c.heads, self.c.d // self.c.heads
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, h, hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # flash-style kernel, no T x T matrix kept
        x = x + self.o(a.transpose(1, 2).reshape(B, T, -1))
        g, u = self.gate_up(self.n2(x)).chunk(2, -1)
        return x + self.down(F.silu(g) * u)


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        cos, sin = rope_tables(c.seq, c.d // c.heads, c.rope_theta, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for b in self.blocks:   # scale residual-branch outputs down with depth (GPT-2 style)
            nn.init.normal_(b.o.weight, std=0.02 / math.sqrt(2 * c.layers))
            nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        return logits, F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=40):
        for _ in range(n):
            logits = self(idx[:, -self.c.seq:])[:, -1].float() / temperature
            v, _ = logits.topk(top_k)
            logits[logits < v[:, -1:]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], 1)
        return idx


def n_params(model: nn.Module, non_embedding=True) -> int:
    n = sum(p.numel() for p in model.parameters())
    return n - model.emb.weight.numel() if non_embedding else n


def flops_per_token(c: GPTConfig, n: int) -> float:
    """Training FLOPs per token: 6·N for the matmuls (2 forward + 4 backward per weight, → 06.09)
    plus the attention scores and weighted sum: 12·L·d·T (the usual convention counts the full T x T,
    even though causal attention only needs half)."""
    return 6 * n + 12 * c.layers * c.d * c.seq
