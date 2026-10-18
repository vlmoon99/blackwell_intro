"""Lesson 23: a Qwen3 inference engine in ~200 lines of plain PyTorch.

    from engine import Qwen3
    m = Qwen3.load("Qwen/Qwen3-8B")          # BF16 weights straight from the safetensors files
    logits = m.forward(ids)                    # [B, T] -> [B, T, vocab], no cache
    cache = m.new_cache(max_len=4096)
    logits = m.forward(ids, cache, pos0=0)     # prefill: fills the KV cache
    logits = m.forward(next_id, cache, pos0=T) # one decode step: reads the cache, adds one position
    step = m.graph_step(cache, bucket=1024)    # the same decode step, captured in a CUDA graph

Everything a transformer block does is here: RMSNorm, rotary position embeddings (RoPE), grouped-query
attention with Qwen3's extra q/k norms, and a SwiGLU MLP. No transformers, no flash-attn: the only
library call that isn't a matmul is torch's scaled_dot_product_attention (lesson 24 writes that one by hand).
"""
from __future__ import annotations

import json
import math
import pathlib

import torch
import torch.nn.functional as F
from safetensors import safe_open

DEV = "cuda"


def snapshot(model_id: str) -> pathlib.Path:
    d = pathlib.Path.home() / ".cache/huggingface/hub" / ("models--" + model_id.replace("/", "--")) / "snapshots"
    return sorted(d.glob("*"))[-1]


def rms_norm(x, w, eps):
    """x / sqrt(mean(x^2) + eps) * w, computed in FP32 like the reference (→ 06.07: BF16 sums lose bits)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope(x, cos, sin):
    """Rotate pairs (x_i, x_{i+d/2}) by a position-dependent angle (→ 06.01: a 2-D rotation per pair).
    x: [B, T, H, D], cos/sin: [T, D] (or [B, T, D])."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rot = torch.cat((-x2, x1), -1)
    if cos.dim() == 2:
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    else:
        cos, sin = cos[:, :, None, :], sin[:, :, None, :]
    return x * cos.to(x.dtype) + rot * sin.to(x.dtype)       # in BF16, exactly like the reference implementation


class Cache:
    """Preallocated K and V for every layer: [layers, B, kv_heads, max_len, head_dim]. Nothing is ever
    concatenated or re-allocated: step t writes position t, attention reads positions 0..t."""

    def __init__(self, cfg, max_len, batch=1, dtype=torch.bfloat16):
        shape = (cfg["num_hidden_layers"], batch, cfg["num_key_value_heads"], max_len, cfg["head_dim"])
        self.k = torch.zeros(shape, device=DEV, dtype=dtype)
        self.v = torch.zeros(shape, device=DEV, dtype=dtype)
        self.max_len = max_len

    @property
    def nbytes(self):
        return self.k.numel() * self.k.element_size() * 2


class Qwen3:
    def __init__(self, cfg: dict, w: dict):
        self.cfg = cfg
        self.L, self.H, self.KV, self.D = (cfg["num_hidden_layers"], cfg["num_attention_heads"],
                                           cfg["num_key_value_heads"], cfg["head_dim"])
        self.eps = cfg["rms_norm_eps"]
        self.embed = w["model.embed_tokens.weight"]
        self.norm = w["model.norm.weight"]
        self.lm_head = self.embed if cfg.get("tie_word_embeddings") else w["lm_head.weight"]
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            g = lambda n: w[p + n]
            self.layers.append({
                # q, k, v share their input: one matmul instead of three (vLLM does the same, lesson 20)
                "qkv": torch.cat([g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight")]),
                "o": g("self_attn.o_proj.weight"),
                "q_norm": g("self_attn.q_norm.weight"), "k_norm": g("self_attn.k_norm.weight"),
                "in_norm": g("input_layernorm.weight"), "post_norm": g("post_attention_layernorm.weight"),
                "gate_up": torch.cat([g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")]),   # same trick
                "down": g("mlp.down_proj.weight"),
            })
        # RoPE tables: angle(pos, i) = pos / theta^(2i/D)
        inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, self.D, 2, device=DEV).float() / self.D))
        ang = torch.outer(torch.arange(cfg["max_position_embeddings"], device=DEV).float(), inv)
        ang = torch.cat([ang, ang], -1)
        self.cos, self.sin = ang.cos(), ang.sin()

    # ------------------------------------------------------------------------------------------ loading
    @classmethod
    def load(cls, model_id="Qwen/Qwen3-8B", dtype=torch.bfloat16):
        snap = snapshot(model_id)
        cfg = json.loads((snap / "config.json").read_text())
        w = {}
        for f in sorted(snap.glob("*.safetensors")):
            with safe_open(f, "pt", device=DEV) as fh:
                for k in fh.keys():
                    w[k] = fh.get_tensor(k).to(dtype)
        m = cls(cfg, w)
        m.snapshot = snap
        return m

    def new_cache(self, max_len, batch=1):
        return Cache(self.cfg, max_len, batch)

    def weight_bytes_per_token(self):
        """Bytes read from memory for one decode token: every weight once, except the embedding table
        (one row). The KV cache comes on top (Cache.nbytes for the used length)."""
        n = sum(t.numel() for l in self.layers for t in l.values()) + self.norm.numel() + self.lm_head.numel()
        return n * 2

    # ------------------------------------------------------------------------------------------ forward
    def block(self, x, l, cos, sin, cache, i, pos0, mask):
        B, T, _ = x.shape
        h = rms_norm(x, l["in_norm"], self.eps)
        qkv = h @ l["qkv"].T
        q, k, v = qkv.split([self.H * self.D, self.KV * self.D, self.KV * self.D], -1)
        q = rms_norm(q.view(B, T, self.H, self.D), l["q_norm"], self.eps)       # Qwen3: norm each head's q and k
        k = rms_norm(k.view(B, T, self.KV, self.D), l["k_norm"], self.eps)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.view(B, T, self.KV, self.D).transpose(1, 2)
        if cache is not None:
            if isinstance(pos0, torch.Tensor):                                   # graph mode: position is a tensor
                cache.k[i].index_copy_(2, pos0, k)
                cache.v[i].index_copy_(2, pos0, v)
                k, v = cache.k[i][:, :, : mask.shape[-1]], cache.v[i][:, :, : mask.shape[-1]]
            else:
                cache.k[i][:, :, pos0:pos0 + T] = k
                cache.v[i][:, :, pos0:pos0 + T] = v
                k, v = cache.k[i][:, :, : pos0 + T], cache.v[i][:, :, : pos0 + T]
        # grouped-query attention: 32 query heads share 8 K/V heads (enable_gqa does the sharing, no copies)
        causal = mask is None and T > 1 and (cache is None or pos0 == 0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=True)
        x = x + a.transpose(1, 2).reshape(B, T, -1) @ l["o"].T
        h = rms_norm(x, l["post_norm"], self.eps)
        gate, up = (h @ l["gate_up"].T).chunk(2, -1)
        return x + (F.silu(gate) * up) @ l["down"].T                             # SwiGLU MLP

    @torch.inference_mode()
    def forward(self, ids, cache=None, pos0=0, last_only=False):
        """ids [B, T]. No cache: plain causal forward. With cache: writes positions pos0..pos0+T-1."""
        B, T = ids.shape
        x = self.embed[ids]
        cos, sin = self.cos[pos0:pos0 + T], self.sin[pos0:pos0 + T]
        mask = None
        if cache is not None and pos0 > 0 and T > 1:   # chunk after earlier tokens: causal with an offset
            mask = torch.ones(T, pos0 + T, dtype=torch.bool, device=DEV).tril(pos0)
        for i, l in enumerate(self.layers):
            x = self.block(x, l, cos, sin, cache, i, pos0, mask)
        x = rms_norm(x[:, -1:] if last_only else x, self.norm, self.eps)
        return (x @ self.lm_head.T).float()

    # ------------------------------------------------------------------------------------------ CUDA graph
    def graph_step(self, cache, bucket):
        """Capture one decode step (batch 1) for contexts up to `bucket` tokens. Returns step(token_id, pos) ->
        logits. A graph replays fixed shapes, so attention always reads `bucket` cache slots (masked)."""
        tok = torch.zeros(1, 1, dtype=torch.long, device=DEV)
        # Warm-up and capture really run the step, which writes K/V at `pos`. Point it at the last slot:
        # nothing reads that slot before the step that owns it overwrites it. (At pos = 0 it would silently
        # destroy the prompt's first cached position: a bug this lesson's check caught.)
        pos = torch.full((1,), bucket - 1, dtype=torch.long, device=DEV)
        ar = torch.arange(bucket, device=DEV)

        def run():
            x = self.embed[tok]
            cos, sin = self.cos[pos][None], self.sin[pos][None]                  # [1, 1, D]
            mask = (ar <= pos).view(1, 1, 1, bucket)                              # attend to 0..pos only
            for i, l in enumerate(self.layers):
                x = self.block(x, l, cos, sin, cache, i, pos, mask)
            return (rms_norm(x, self.norm, self.eps) @ self.lm_head.T).float()

        with torch.inference_mode():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    run()                                                         # warm up outside the graph
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = run()

        def step(token_id: int | torch.Tensor, position: int):
            tok.fill_(token_id) if isinstance(token_id, int) else tok.copy_(token_id.view(1, 1))
            pos.fill_(position)
            g.replay()
            return out
        # A graph stores raw addresses. `ar` is only used inside run(), so Python would free it when this
        # function returns, and the next allocation could reuse that memory: the mask would read garbage
        # (found by lesson 27). Keep every tensor the graph reads alive as long as `step` lives.
        step.keep_alive = (ar, tok, pos, g, out, run)
        return step


@torch.inference_mode()
def generate(m: Qwen3, prompt_ids: list[int], n_new: int, mode="graph", sampler=None, bucket=None):
    """Greedy (or sampled) generation. mode: 'nocache' | 'cache' | 'graph'. Returns the new token ids."""
    ids = torch.tensor([prompt_ids], device=DEV)
    pick = sampler or (lambda logits, hist: int(logits.argmax()))
    out = []
    if mode == "nocache":
        for _ in range(n_new):
            t = pick(m.forward(ids, last_only=True)[0, -1], out)
            out.append(t)
            ids = torch.cat([ids, torch.tensor([[t]], device=DEV)], 1)
        return out
    total = len(prompt_ids) + n_new
    cache = m.new_cache(bucket or total)
    t = pick(m.forward(ids, cache, 0, last_only=True)[0, -1], out)
    out.append(t)
    step = m.graph_step(cache, bucket or total) if mode == "graph" else None
    for p in range(len(prompt_ids), total - 1):
        logits = step(t, p) if step else m.forward(torch.tensor([[t]], device=DEV), cache, p)
        t = pick(logits.view(-1, logits.shape[-1])[-1], out)
        out.append(t)
    return out
