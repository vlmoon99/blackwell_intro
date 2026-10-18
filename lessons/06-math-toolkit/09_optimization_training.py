"""Lesson 06 · Chapter 09: Optimization and training maths.

(a) SGD vs SGD+momentum vs AdamW on an ill-conditioned regression: steps to reach a target loss.
(b) Minibatch gradient noise vs batch size (should fall like 1/sqrt(B)).
(c) Memory calculator: full fine-tune, 8-bit Adam, LoRA, QLoRA and inference for 0.6B-70B models.
(d) Real peak memory of one AdamW training step on the GPU vs the 16 bytes/param formula,
    with and without gradient checkpointing.
(e) Achieved TFLOPS of a training step vs 6·N·tokens -> MFU against the BF16 peak.

    uv run -q lessons/06-math-toolkit/09_optimization_training.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from common.bench import gpu_name, save_table, time_cuda

OUT = pathlib.Path(__file__).resolve().parent / "results"
DEV = "cuda"
BF16_PEAK_TFLOPS = 84.0  # measured in lesson 04 (8192^3 BF16 matmul)
USABLE_GB = 115.0        # assumed usable unified memory for one job


# ---------------------------------------------------------------- (a) optimizers
def make_problem(n=4096, d=128, cond=1000.0, seed=0):
    """Least squares with feature scales spread over `cond` -> Hessian condition number ~cond."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    scales = torch.logspace(0, math.log10(math.sqrt(cond)), d)  # Hessian eigen ~ scale^2
    X = torch.randn(n, d, generator=g) * scales
    w_true = torch.randn(d, generator=g)
    y = X @ w_true + 0.01 * torch.randn(n, generator=g)
    X, y = X.to(DEV), y.to(DEV)
    w_star = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze(1)
    loss_star = 0.5 * ((X @ w_star - y) ** 2).mean().item()
    H = X.T @ X / n
    eig = torch.linalg.eigvalsh(H)
    return X, y, loss_star, eig.max().item(), eig.min().item()


def run_opt(name, lr, X, y, loss_star, target_gap, max_steps=20000, batch=256, seed=1):
    torch.manual_seed(seed)
    w = torch.zeros(X.shape[1], device=DEV, requires_grad=True)
    if name == "SGD":
        opt = torch.optim.SGD([w], lr=lr)
    elif name == "SGD+momentum 0.9":
        opt = torch.optim.SGD([w], lr=lr, momentum=0.9)
    else:
        opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.0)
    n = X.shape[0]
    for step in range(1, max_steps + 1):
        idx = torch.randint(0, n, (batch,), device=DEV)
        loss = 0.5 * ((X[idx] @ w - y[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 10 == 0:
            with torch.no_grad():
                full = 0.5 * ((X @ w - y) ** 2).mean().item()
            if not math.isfinite(full) or full > 1e12:
                return None, "diverged"
            if full - loss_star < target_gap:
                return step, f"{full - loss_star:.2e}"
    with torch.no_grad():
        full = 0.5 * ((X @ w - y) ** 2).mean().item()
    return None, f"{full - loss_star:.2e}"


def part_a():
    X, y, loss_star, lmax, lmin = make_problem()
    loss0 = 0.5 * (y ** 2).mean().item()
    target = 1e-4 * loss0  # within 0.01% of the starting loss above the optimum
    print(f"Hessian eigenvalues: max {lmax:.1f}, min {lmin:.3f}, condition {lmax / lmin:.0f}; "
          f"SGD stability limit lr < 2/lambda_max = {2 / lmax:.4f}")
    rows = []
    grids = {
        "SGD": [0.25 / lmax, 0.5 / lmax, 1.0 / lmax, 1.9 / lmax, 2.5 / lmax],
        "SGD+momentum 0.9": [0.1 / lmax, 0.5 / lmax, 1.0 / lmax, 2.0 / lmax, 3.0 / lmax],
        "AdamW": [0.003, 0.01, 0.03, 0.1],
    }
    best = {}
    for name, lrs in grids.items():
        for lr in lrs:
            steps, gap = run_opt(name, lr, X, y, loss_star, target)
            rows.append({"optimizer": name,
                         "lr": f"{lr:.2g} (= {lr * lmax:.2f}/λmax)" if name != "AdamW" else f"{lr:g} (no λ link)",
                         "steps to target": steps if steps else "not reached (20000)",
                         "final gap": gap})
            if steps and (name not in best or steps < best[name][0]):
                best[name] = (steps, lr)
    save_table(rows, OUT / "09_optimizers",
               f"(a) Ill-conditioned least squares (cond ~{lmax / lmin:.0f}), batch 256, start loss {loss0:.0f}, "
               f"target = within {target:.2g} of the optimum")
    return {"lambda_max": lmax, "lambda_min": lmin, "best": best}


# ---------------------------------------------------------------- (b) gradient noise
def part_b():
    X, y, *_ = make_problem(n=65536, d=128, cond=100.0, seed=2)
    w = torch.randn(X.shape[1], device=DEV) * 0.1

    def grad(idx):
        r = X[idx] @ w - y[idx]
        return X[idx].T @ r / len(idx)

    g_full = grad(torch.arange(X.shape[0], device=DEV))
    rows = []
    base = None
    for B in [8, 32, 128, 512, 2048]:
        errs = []
        for s in range(200):
            idx = torch.randint(0, X.shape[0], (B,), device=DEV)
            errs.append((grad(idx) - g_full).norm().item())
        e = sum(errs) / len(errs)
        base = base or e * math.sqrt(8)
        rows.append({"batch B": B, "|g_B - g| (mean of 200)": f"{e:.3f}",
                     "relative to |g|": f"{e / g_full.norm().item():.3f}",
                     "predicted c/sqrt(B)": f"{base / math.sqrt(B):.3f}"})
    save_table(rows, OUT / "09_grad_noise", "(b) Minibatch gradient error vs batch size")


# ---------------------------------------------------------------- (c) memory calculator
# Public configs (Qwen3 family + Llama-3-70B): layers, hidden, q_dim, kv_dim, ffn, vocab, tied
CONFIGS = {
    "0.6B (Qwen3-0.6B)": dict(L=28, d=1024, q=2048, kv=1024, ff=3072, V=151936, tied=True),
    "8B (Qwen3-8B)": dict(L=36, d=4096, q=4096, kv=1024, ff=12288, V=151936, tied=False),
    "14B (Qwen3-14B)": dict(L=40, d=5120, q=5120, kv=1024, ff=17408, V=151936, tied=False),
    "32B (Qwen3-32B)": dict(L=64, d=5120, q=8192, kv=1024, ff=25600, V=151936, tied=False),
    "70B (Llama-3-70B)": dict(L=80, d=8192, q=8192, kv=1024, ff=28672, V=128256, tied=False),
}


def dense_params(c):
    attn = c["d"] * c["q"] + 2 * c["d"] * c["kv"] + c["q"] * c["d"]
    mlp = 3 * c["d"] * c["ff"]
    emb = c["V"] * c["d"] * (1 if c["tied"] else 2)
    return c["L"] * (attn + mlp + 2 * c["d"]) + emb


def lora_params(c, r=16):
    """LoRA on all 7 linear layers per block: r*(d_in + d_out) each."""
    d, q, kv, ff = c["d"], c["q"], c["kv"], c["ff"]
    per = r * ((d + q) + 2 * (d + kv) + (q + d) + 2 * (d + ff) + (ff + d))
    return c["L"] * per


def part_c():
    rows = []
    for name, c in CONFIGS.items():
        N = dense_params(c)
        NL = lora_params(c)
        cases = {
            "full FT, AdamW (16 B/p)": 16 * N,
            "full FT, 8-bit Adam (10 B/p)": 10 * N,
            "LoRA r=16, BF16 base": 2 * N + 16 * NL,
            "QLoRA r=16, 4-bit base": 0.5625 * N + 16 * NL,
            "inference BF16": 2 * N,
            "inference NVFP4": 0.5625 * N,
        }
        row = {"model": name, "params (B)": f"{N / 1e9:.2f}",
               "LoRA params (M)": f"{NL / 1e6:.0f} ({100 * NL / N:.2f}%)"}
        for k, b in cases.items():
            gb = b / 1e9
            size = f"{gb:.1f}" if gb < 10 else f"{gb:.0f}"
            row[k] = f"{size} GB {'✅' if gb < USABLE_GB else '❌'}"
        rows.append(row)
    save_table(rows, OUT / "09_memory_calculator",
               f"(c) Memory for weights + grads + optimizer only (no activations, no KV cache); "
               f"✅ = fits in ~{USABLE_GB:.0f} GB")


# ---------------------------------------------------------------- (d)+(e) real training step
class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        return x + self.down(torch.nn.functional.gelu(self.up(self.norm(x))))


class MLPNet(nn.Module):
    """Stack of residual MLP blocks: all FLOPs are matmuls, so 6·N·tokens is exact."""

    def __init__(self, d=1024, depth=20, ckpt=False):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
        self.ckpt = ckpt

    def forward(self, x):
        for b in self.blocks:
            x = checkpoint(b, x, use_reentrant=False) if self.ckpt else b(x)
        return x


def train_step_stats(ckpt: bool, d=1024, depth=20, tokens=16384):
    torch.manual_seed(0)
    torch.cuda.empty_cache()
    model = MLPNet(d, depth, ckpt).to(DEV)  # FP32 master weights
    N = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    x = torch.randn(tokens, d, device=DEV)
    target = torch.randn(tokens, d, device=DEV)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ((model(x).float() - target) ** 2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=False)  # keep grads allocated, like a real loop

    step()  # creates grads + Adam states
    torch.cuda.synchronize()
    static = torch.cuda.memory_allocated() - x.numel() * 4 * 2  # minus input + target
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    step()
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - base
    t = time_cuda(step, warmup=3, iters=10)
    del model, opt, x, target
    torch.cuda.empty_cache()
    return N, static, peak_extra, t


def part_de():
    rows_mem, rows_mfu = [], []
    tokens = 16384
    for ckpt in [False, True]:
        N, static, peak_extra, t = train_step_stats(ckpt, tokens=tokens)
        rows_mem.append({
            "gradient checkpointing": "on" if ckpt else "off",
            "params N": f"{N / 1e6:.0f} M",
            "formula 16·N": f"{16 * N / 1e9:.2f} GB",
            "measured static (weights+grads+Adam)": f"{static / 1e9:.2f} GB",
            "measured extra at peak (activations, temps)": f"{peak_extra / 1e9:.2f} GB",
        })
        model_flops = 6 * N * tokens
        rows_mfu.append({
            "gradient checkpointing": "on" if ckpt else "off",
            "tokens/step": tokens,
            "step time": f"{t * 1e3:.1f} ms",
            "6·N·tokens": f"{model_flops / 1e12:.2f} TFLOP",
            "achieved (model FLOPs)": f"{model_flops / t / 1e12:.1f} TFLOPS",
            f"MFU vs {BF16_PEAK_TFLOPS:.0f}": f"{100 * model_flops / t / 1e12 / BF16_PEAK_TFLOPS:.0f}%",
            "tokens/s": f"{tokens / t:,.0f}",
        })
    save_table(rows_mem, OUT / "09_train_memory",
               "(d) One AdamW step, FP32 master weights + BF16 autocast, 16384 tokens × d=1024")
    save_table(rows_mfu, OUT / "09_train_mfu", "(e) Training-step speed and MFU (model FLOPs = 6·N·tokens)")


if __name__ == "__main__":
    print(f"GPU: {gpu_name()}")
    a = part_a()
    part_b()
    part_c()
    part_de()
    (OUT / "09_summary.json").write_text(json.dumps(
        {"lambda_max": a["lambda_max"], "lambda_min": a["lambda_min"],
         "best": {k: {"steps": v[0], "lr": v[1]} for k, v in a["best"].items()}}, indent=2))
