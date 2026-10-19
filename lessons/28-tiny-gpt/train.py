"""Lesson 28: the training loop. AdamW, warmup + cosine learning rate, gradient clipping, BF16 autocast,
optional torch.compile, checkpointing, and a measurement of throughput and MFU.

    uv run -q lessons/28-tiny-gpt/train.py --size base --steps 3000          # one run (run.py runs them all)
    uv run -q lessons/28-tiny-gpt/train.py --size tiny --steps 30 --smoke    # quick check
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from data import load  # noqa: E402
from model import GPT, SIZES, flops_per_token, n_params  # noqa: E402

RES = HERE / "results"
CKPT = ROOT / "models" / "tiny-gpt"
dev = "cuda"


def peak_bf16_tflops() -> float:
    """The best BF16 matmul throughput measured in lesson 02 (the ceiling MFU is measured against)."""
    f = ROOT / "lessons/02-roofline/results/matmul_sweep.json"
    return max(r["TFLOPS"] for r in json.loads(f.read_text()))


class Batches:
    """Random windows of seq+1 bytes from a memmapped file: x = bytes[i:i+seq], y = bytes[i+1:i+seq+1]."""

    def __init__(self, split, batch, seq, seed=0):
        self.d, self.b, self.s = load(split), batch, seq
        self.rng = np.random.default_rng(seed)

    def __call__(self):
        ix = self.rng.integers(0, len(self.d) - self.s - 1, self.b)
        w = torch.from_numpy(np.stack([self.d[i:i + self.s + 1] for i in ix]).astype(np.int64))
        w = w.pin_memory().to(dev, non_blocking=True)
        return w[:, :-1], w[:, 1:]


def lr_at(step, steps, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))     # cosine down to 10% of peak


@torch.no_grad()
def evaluate(model, batches, n, amp):
    model.eval()
    tot = 0.0
    for _ in range(n):
        x, y = batches()
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            tot += model(x, y)[1].item()
    model.train()
    return tot / n


def train(size="base", steps=3000, batch=32, lr=1e-3, warmup=200, amp=True, compile_=True, eval_every=250,
          sample_every=1000, tag=None, save=True, seed=0, log=True, measure_from=None):
    torch.manual_seed(seed)
    c = SIZES[size]
    model = GPT(c).to(dev)
    N = n_params(model)
    fpt = flops_per_token(c, N)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    fwd = torch.compile(model) if compile_ else model
    train_b, val_b = Batches("train", batch, c.seq, seed), Batches("val", batch, c.seq, seed + 1)
    tag = tag or f"{size}-{'bf16' if amp else 'fp32'}{'-compiled' if compile_ else ''}-b{batch}"
    tokens_per_step = batch * c.seq
    measure_from = measure_from if measure_from is not None else min(steps // 4, 50)   # skip compile + warm-up
    hist, samples = [], []
    side = 0.0          # seconds spent on eval / sampling inside the measured window (subtracted)
    torch.cuda.reset_peak_memory_stats()
    t0 = t_meas = time.time()
    for step in range(steps):
        if step == measure_from:
            torch.cuda.synchronize()
            t_meas = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        x, y = train_b()
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            _, loss = fwd(x, y)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize() if step >= measure_from and (step % eval_every == 0 or step == steps - 1) else None
        t_side = time.time()
        if step % eval_every == 0 or step == steps - 1:
            vl = evaluate(fwd, val_b, 10, amp)
            hist.append({"step": step, "tokens M": (step + 1) * tokens_per_step / 1e6, "train loss": loss.item(),
                         "val loss": vl, "grad norm": gnorm.item(), "lr": opt.param_groups[0]["lr"]})
            if log:
                print(f"{tag} step {step:5d}  train {loss.item():.3f}  val {vl:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if sample_every and (step % sample_every == 0 or step == steps - 1) and step > 0:
            prompt = torch.tensor([list(b"Once upon a time")], device=dev)
            out = model.generate(prompt, 200)[0].tolist()
            samples.append({"step": step, "val loss": hist[-1]["val loss"],
                            "text": bytes(out).decode("utf-8", "replace")})
        if step >= measure_from:
            side += time.time() - t_side
    torch.cuda.synchronize()
    secs = time.time() - t_meas - side
    tok_s = (steps - measure_from) * tokens_per_step / secs
    tflops = tok_s * fpt / 1e12
    res = {"tag": tag, "size": size, "params M (non-embedding)": N / 1e6, "config": c.as_dict(), "steps": steps,
           "batch": batch, "tokens per step": tokens_per_step, "amp bf16": amp, "compiled": compile_,
           "flops per token": fpt, "tokens/s": tok_s, "TFLOPS": tflops, "MFU %": 100 * tflops / peak_bf16_tflops(),
           "peak memory GB": torch.cuda.max_memory_allocated() / 1e9, "final val loss": hist[-1]["val loss"],
           "wall s": time.time() - t0, "history": hist, "samples": samples}
    if save:
        CKPT.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": c.as_dict(), "step": steps}, CKPT / f"{tag}.pt")
        RES.mkdir(exist_ok=True)
        (RES / f"train_{tag}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="base", choices=SIZES)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny check, saves nothing")
    a = ap.parse_args()
    r = train(a.size, a.steps, a.batch, a.lr, warmup=min(200, a.steps // 10 + 1), amp=not a.fp32,
              compile_=not a.no_compile, eval_every=max(1, a.steps // 5), sample_every=0 if a.smoke else 1000,
              save=not a.smoke)
    print({k: v for k, v in r.items() if k not in ("history", "samples", "config")})
