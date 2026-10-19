"""Lesson 31: check every building block before training with it.

    uv run -q lessons/31-low-precision-training/check.py
"""
from __future__ import annotations

import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from common.bench import save_table  # noqa: E402
from common.formats import nvfp4_dequantize, nvfp4_quantize  # noqa: E402
from lowp import LowpLinear, fq_nvfp4, fq_nvfp4_2d, rel, rht16  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
rows = []


def add(check, value, note):
    rows.append({"check": check, "value": value, "note": note})
    print(rows[-1])


# 1. our fast fake-NVFP4 vs lesson 15's reference quantizer
x = torch.randn(512, 1024, device=dev) * torch.rand(512, 1, device=dev) * 3
ref = nvfp4_dequantize(*nvfp4_quantize(x)).float()
ours = fq_nvfp4(x).float()
add("fq_nvfp4 (round to nearest) vs common/formats.py", f"{(ours == ref).float().mean().item() * 100:.4f}% identical",
    "differences only at exact ties (common/formats rounds ties down, torch.round to even)")
add("NVFP4 relative error (Gaussian-ish)", f"{rel(ours, x):.4f}", "~9.5% as in lesson 15")

# 2. stochastic rounding is unbiased: the average of many roundings converges to x
v = torch.rand(4096, 16, device=dev) * 6 - 3
acc = torch.zeros_like(v)
n = 2000
for _ in range(n):
    acc += fq_nvfp4(v, sr=True)
bias_sr = rel(acc / n, v)
add("stochastic rounding: |mean of 2000 roundings - x| / |x|", f"{bias_sr:.4f}", "-> 0 as rounds grow (unbiased)")
add("round to nearest: |rounded - x| / |x| (same values)", f"{rel(fq_nvfp4(v), v):.4f}", "a fixed bias that never averages out")

# 3. 16x16 tiles: W and W^T quantize to the same tensor
w = torch.randn(256, 512, device=dev)
add("2D tiles: fq(W)^T == fq(W^T)", str(torch.equal(fq_nvfp4_2d(w).t(), fq_nvfp4_2d(w.t().contiguous()))),
    "with 1D blocks the forward and backward weights differ:")
add("1D blocks: |fq(W)^T - fq(W^T)| / |W|", f"{rel(fq_nvfp4(w).t(), fq_nvfp4(w.t().contiguous())):.4f}", "")

# 4. Hadamard: orthonormal, product unchanged, outliers spread
a, b = torch.randn(64, 4096, device=dev), torch.randn(32, 4096, device=dev)
s = (torch.randint(0, 2, (16,), device=dev) * 2 - 1).float()
add("RHT: A·B^T unchanged", f"{rel(rht16(a, s) @ rht16(b, s).t(), a @ b.t()):.2e}", "float32 rounding only")
# What RHT is for: the error of a *product* whose operands have outliers along the summed dimension.
B = torch.randn(256, 8192, device=dev)
for name, A in (("Gaussian", torch.randn(512, 8192, device=dev)),
                ("rare spikes x50 (1 in 256)", torch.randn(512, 8192, device=dev).index_put_(
                    (torch.arange(512, device=dev)[:, None], torch.arange(0, 8192, 256, device=dev)[None]),
                    torch.randn(512, 32, device=dev) * 50)),
                ("heavy tail (Student-t, 3 dof)", torch.distributions.StudentT(3.0).sample((512, 8192)).to(dev)),
                ("per-token scale (log-normal)", torch.randn(512, 8192, device=dev) * torch.exp(1.5 * torch.randn(1, 8192, device=dev)))):
    ref = A @ B.t()
    plain = fq_nvfp4(A) @ fq_nvfp4(B).t()
    rot = fq_nvfp4(rht16(A, s)) @ fq_nvfp4(rht16(B, s)).t()
    add(f"A·B^T error in NVFP4, plain / with RHT: {name}", f"{rel(plain, ref):.4f} / {rel(rot, ref):.4f}", "")

# 5. the linears: forward and gradients vs BF16
lin = torch.nn.Linear(1024, 2048, bias=False, device=dev)
X = torch.randn(4096, 1024, device=dev, requires_grad=True)
G = torch.randn(4096, 2048, device=dev)
y0 = X.to(torch.bfloat16) @ lin.weight.to(torch.bfloat16).t()
y0.backward(G.to(torch.bfloat16))
dx0, dw0 = X.grad.clone(), lin.weight.grad.clone()
for mode in ("fp8", "nvfp4-fwd", "nvfp4-rtn", "nvfp4-sr", "nvfp4-sr-rht", "nvfp4-recipe"):
    X.grad, lin.weight.grad = None, None
    m = LowpLinear(lin, mode)
    y = m(X)
    y.backward(G.to(y.dtype))
    add(f"{mode}: rel. error y / dX / dW vs BF16",
        f"{rel(y, y0):.4f} / {rel(X.grad, dx0):.4f} / {rel(lin.weight.grad, dw0):.4f}", "")

save_table(rows, HERE / "results" / "check", "Lesson 31 building-block checks")
