"""Lesson 31: train lesson 28's GPT with the block linears in BF16, FP8 or NVFP4. Same init, same data order,
same tokens for every variant; only the precision of the 4 linears per block changes. The embedding, the
attention maths, the norms and the output head stay BF16 (autocast), as in real low-precision recipes.

    uv run -q --with torchao lessons/31-low-precision-training/train_lowp.py --variant fp8-ours --steps 1000
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
L28 = ROOT / "lessons/28-tiny-gpt"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(L28))
sys.path.insert(0, str(HERE))
from model import GPT, SIZES, flops_per_token, n_params  # noqa: E402  (lesson 28)
from train import Batches, evaluate, lr_at, peak_bf16_tflops  # noqa: E402  (lesson 28)
from lowp import NVFP4_MODES, convert  # noqa: E402

RES = HERE / "results"
dev = "cuda"

VARIANTS = {   # name -> (linear mode or None, torch.compile?, BF16 blocks kept at the end)
    "bf16": (None, False, 0),
    "bf16-compiled": (None, True, 0),
    "fp8-ours": ("fp8", False, 0),
    "fp8-torchao-compiled": ("torchao", True, 0),
    **{m: (m, False, 0) for m in NVFP4_MODES},
    "nvfp4-recipe-last-bf16": ("nvfp4-recipe", False, 1),
}


def build(variant, size, seed):
    mode, compile_, keep = VARIANTS[variant]
    torch.manual_seed(seed)
    model = GPT(SIZES[size]).to(dev)
    n_conv = 0
    if mode == "torchao":
        from torchao.float8 import convert_to_float8_training
        convert_to_float8_training(model, module_filter_fn=lambda m, fqn: fqn.startswith("blocks."))
        n_conv = sum(type(m).__name__ == "Float8Linear" for m in model.modules())
    elif mode:
        n_conv = convert(model, mode, keep)
    return model, (torch.compile(model) if compile_ else model), n_conv


def run(variant, size="base", steps=1000, batch=32, lr=1e-3, warmup=100, seed=0, eval_every=100, log=True):
    model, fwd, n_conv = build(variant, size, seed)
    c = SIZES[size]
    N = n_params(model)
    fpt = flops_per_token(c, N)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    train_b, val_b = Batches("train", batch, c.seq, seed), Batches("val", batch, c.seq, seed + 1)
    tps = batch * c.seq
    measure_from = min(50, steps // 4)
    hist, side = [], 0.0
    torch.cuda.reset_peak_memory_stats()
    t0 = t_meas = time.time()
    for step in range(steps):
        if step == measure_from:
            torch.cuda.synchronize()
            t_meas = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        x, y = train_b()
        with torch.autocast("cuda", torch.bfloat16):
            _, loss = fwd(x, y)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % eval_every == 0 or step == steps - 1:
            torch.cuda.synchronize()
            ts = time.time()
            vl = evaluate(fwd, val_b, 10, True)
            hist.append({"step": step, "tokens M": (step + 1) * tps / 1e6, "train loss": loss.item(), "val loss": vl,
                         "grad norm": gn.item()})
            if log:
                print(f"{variant:24s} step {step:5d} train {loss.item():.3f} val {vl:.3f} ({time.time() - t0:.0f}s)",
                      flush=True)
            if step >= measure_from:
                side += time.time() - ts
    torch.cuda.synchronize()
    tok_s = (steps - measure_from) * tps / (time.time() - t_meas - side)
    return {"variant": variant, "size": size, "linears converted": n_conv, "steps": steps, "tokens M": steps * tps / 1e6,
            "tokens/s": tok_s, "model TFLOPS": tok_s * fpt / 1e12, "MFU % (of BF16 peak)": 100 * tok_s * fpt / 1e12 / peak_bf16_tflops(),
            "peak memory GB": torch.cuda.max_memory_allocated() / 1e9, "final val loss": hist[-1]["val loss"],
            "diverged": any(h["val loss"] != h["val loss"] or h["val loss"] > 10 for h in hist), "history": hist}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="bf16", choices=VARIANTS)
    ap.add_argument("--size", default="base")
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    r = run(a.variant, a.size, a.steps)
    print(json.dumps({k: v for k, v in r.items() if k != "history"}, indent=1))
