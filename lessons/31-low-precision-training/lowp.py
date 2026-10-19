"""Lesson 31: the low-precision building blocks for training.

  fq_nvfp4      fake NVFP4 (quantize + dequantize) along the last dim, round-to-nearest or stochastic rounding
  fq_nvfp4_2d   fake NVFP4 with 16 x 16 blocks: the same quantized weight works for W and W^T
  rht16         random Hadamard transform on blocks of 16 (orthonormal, so A·B^T is unchanged)
  FP8Linear     real FP8 training: E4M3 weights/activations, E5M2 gradients, torch._scaled_mm in all 3 matmuls
  NVFP4Linear   NVFP4 training, simulated in BF16, with the parts of NVIDIA's recipe switched on one by one
  convert       swap a lesson 28 GPT's block linears for one of the above (the head stays BF16)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

E4M3_MAX, E5M2_MAX, FP4_MAX = 448.0, 57344.0, 6.0


# ----------------------------------------------------------------------------------------- NVFP4 (simulated)
def _fp4_round(a: torch.Tensor, sr: bool) -> torch.Tensor:
    """Round magnitudes a in [0, 6] onto the FP4 grid {0, .5, 1, 1.5, 2, 3, 4, 6}.
    The grid step is 0.5 below 2, 1 between 2 and 4, 2 above 4 (→ 06.07)."""
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    if not sr:
        return torch.round(a / step) * step                      # nearest (ties to even)
    lo = torch.floor(a / step) * step
    p = (a - lo) / step                                          # how far towards the next value
    return lo + step * (torch.rand_like(a) < p)                  # round up with probability p: unbiased on average


def fq_nvfp4(x: torch.Tensor, sr: bool = False) -> torch.Tensor:
    """Fake NVFP4 along the last dim: blocks of 16, FP8 E4M3 block scale, FP32 tensor scale (lesson 15)."""
    shape, C = x.shape, x.shape[-1]
    b = x.float().reshape(-1, C // 16, 16)
    g = b.abs().amax().clamp(min=1e-12) / (FP4_MAX * E4M3_MAX)               # global scale
    bs = (b.abs().amax(-1, keepdim=True) / FP4_MAX / g).clamp(max=E4M3_MAX)
    s = (bs.to(torch.float8_e4m3fn).float() * g).clamp(min=1e-30)              # block scale, rounded to FP8
    v = (b / s).clamp(-FP4_MAX, FP4_MAX)
    return (torch.sign(v) * _fp4_round(v.abs(), sr) * s).reshape(shape).to(x.dtype)


def fq_nvfp4_2d(w: torch.Tensor) -> torch.Tensor:
    """Fake NVFP4 with one scale per 16 x 16 tile. Quantizing W along rows and W^T along rows would give two
    different weights for the forward and backward pass; one tile scale makes them the same tensor."""
    R, C = w.shape
    t = w.float().reshape(R // 16, 16, C // 16, 16).transpose(1, 2)            # [R/16, C/16, 16, 16]
    g = t.abs().amax().clamp(min=1e-12) / (FP4_MAX * E4M3_MAX)
    bs = (t.abs().amax((-1, -2), keepdim=True) / FP4_MAX / g).clamp(max=E4M3_MAX)
    s = (bs.to(torch.float8_e4m3fn).float() * g).clamp(min=1e-30)
    v = (t / s).clamp(-FP4_MAX, FP4_MAX)
    q = torch.sign(v) * _fp4_round(v.abs(), False) * s
    return q.transpose(1, 2).reshape(R, C).to(w.dtype)


_H16 = None


def rht16(x: torch.Tensor, signs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Random Hadamard transform along the last dim, in blocks of 16: x -> (x * signs) @ H16 / 4.
    Orthonormal, so applying it to both operands of a product along their shared dim changes nothing
    mathematically, but it spreads outliers over 16 values before they're quantized."""
    global _H16
    if _H16 is None or _H16.device != x.device:
        h = torch.ones(1, 1)
        for _ in range(4):
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)      # Sylvester construction
        _H16 = (h / 4.0).to(x.device)
    shape = x.shape
    v = x.float().reshape(-1, 16)
    y = (v @ _H16) * signs if inverse else (v * signs) @ _H16     # H16 is symmetric and orthonormal
    return y.reshape(shape).to(x.dtype)


# The fake quantizers are ~20 small element-wise ops each. torch.compile fuses them into a couple of kernels:
# 12-35x faster, and identical except for ~0.06% of values that sit on a rounding boundary (check.py tests eager).
# One compiled version per tensor shape: a training step has ~20 shapes, more than dynamo's default limit of 8
# (past it, it silently falls back to slow eager).
import torch._dynamo
for _k in ("recompile_limit", "cache_size_limit"):
    if hasattr(torch._dynamo.config, _k):
        setattr(torch._dynamo.config, _k, 64)
_fq = torch.compile(fq_nvfp4)
_fq2d = torch.compile(fq_nvfp4_2d)
_rht = torch.compile(rht16)


class _NVFP4Mat(torch.autograd.Function):
    """y = x W^T with NVFP4 operands. Options (NVIDIA's NVFP4 pretraining recipe, switched on one by one):
       bwd   also quantize the two backward matmuls (otherwise: straight-through, backward in BF16)
       sr    stochastic rounding for the gradients (activations/weights always round to nearest)
       rht   random Hadamard transform on the weight-gradient matmul's inputs
       w2d   16 x 16 weight tiles, so forward and backward use the same quantized W"""

    @staticmethod
    def forward(ctx, x, w, bwd, sr, rht, w2d):
        xq = _fq(x.to(torch.bfloat16))
        wq = (_fq2d if w2d else _fq)(w.to(torch.bfloat16))
        ctx.save_for_backward(x.to(torch.bfloat16), xq, wq)
        ctx.opts = (bwd, sr, rht, w2d)
        return xq @ wq.t()

    @staticmethod
    def backward(ctx, g):
        x, xq, wq = ctx.saved_tensors
        bwd, sr, rht, w2d = ctx.opts
        g = g.to(torch.bfloat16)
        if not bwd:                                                   # straight-through: gradient as if unquantized
            return g @ wq, (g.t() @ xq).float(), None, None, None, None
        # dX = G · W  (sum over N): G in blocks along N, W in blocks along N (= W^T along its last dim)
        wt = wq.t() if w2d else _fq(wq.t().contiguous())         # 1D weights must be re-quantized along N
        dx = _fq(g, sr) @ wt.t()
        # dW = G^T · X  (sum over the M tokens): both operands in blocks along M
        gt, xt = g.t().contiguous(), x.t().contiguous()
        if rht:
            signs = (torch.randint(0, 2, (16,), device=g.device) * 2 - 1).float()
            gt, xt = _rht(gt, signs), _rht(xt, signs)
        dw = _fq(gt, sr) @ _fq(xt).t()
        return dx, dw.float(), None, None, None, None


# ----------------------------------------------------------------------------------------- FP8 (real tensor cores)
def _to_fp8(t: torch.Tensor, dtype):
    """Per-tensor dynamic scaling: scale = amax / format max, computed fresh every call."""
    s = t.abs().amax().float().clamp(min=1e-12) / (E4M3_MAX if dtype == torch.float8_e4m3fn else E5M2_MAX)
    return (t.float() / s).to(dtype), s


def _colmajor(t: torch.Tensor) -> torch.Tensor:
    return t.t().contiguous().t()


class _FP8Mat(torch.autograd.Function):
    """All three matmuls of a linear layer on FP8 tensor cores (→ lessons 09, 11):
       forward  y  = X · W^T     E4M3 x E4M3
       dgrad    dX = G · W       E5M2 x E4M3   (gradients need range more than precision)
       wgrad    dW = G^T · X     E5M2 x E4M3"""

    @staticmethod
    def forward(ctx, x, w):
        xq, sx = _to_fp8(x, torch.float8_e4m3fn)
        wq, sw = _to_fp8(w, torch.float8_e4m3fn)
        ctx.save_for_backward(xq, wq, sx, sw)
        return torch._scaled_mm(xq, wq.t(), sx, sw, out_dtype=torch.bfloat16)

    @staticmethod
    def backward(ctx, g):
        xq, wq, sx, sw = ctx.saved_tensors
        gq, sg = _to_fp8(g, torch.float8_e5m2)
        dx = torch._scaled_mm(gq, _colmajor(wq), sg, sw, out_dtype=torch.bfloat16)
        dw = torch._scaled_mm(gq.t().contiguous(), _colmajor(xq), sg, sx, out_dtype=torch.float32)
        return dx, dw


# ----------------------------------------------------------------------------------------- module + conversion
class LowpLinear(nn.Module):
    """Drop-in for nn.Linear (no bias). Keeps the FP32 master weight; only the matmuls change precision."""

    def __init__(self, lin: nn.Linear, mode: str):
        super().__init__()
        self.weight = lin.weight
        self.mode = mode

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if self.mode == "fp8":
            y = _FP8Mat.apply(x2.to(torch.bfloat16), self.weight)
        else:
            y = _NVFP4Mat.apply(x2, self.weight, *NVFP4_MODES[self.mode])
        return y.reshape(*shape[:-1], -1)


#            (bwd,   sr,    rht,   w2d)
NVFP4_MODES = {
    "nvfp4-fwd": (False, False, False, False),     # forward only, backward straight-through in BF16 (= QAT)
    "nvfp4-rtn": (True, False, False, False),      # everything NVFP4, round to nearest everywhere
    "nvfp4-sr": (True, True, False, False),        # + stochastic rounding of gradients
    "nvfp4-sr-rht": (True, True, True, False),     # + random Hadamard transform on the wgrad inputs
    "nvfp4-recipe": (True, True, True, True),      # + 16x16 weight tiles: the paper's full recipe
}


def convert(model: nn.Module, mode: str, keep_bf16_last: int = 0) -> int:
    """Replace the 4 linears in every block (except the last `keep_bf16_last` blocks). Returns how many."""
    n = 0
    blocks = list(model.blocks)
    for b in blocks[: len(blocks) - keep_bf16_last]:
        for name in ("qkv", "o", "gate_up", "down"):
            setattr(b, name, LowpLinear(getattr(b, name), mode))
            n += 1
    return n


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30)).item()


__all__ = ["fq_nvfp4", "fq_nvfp4_2d", "rht16", "LowpLinear", "NVFP4_MODES", "convert", "rel", "math"]
