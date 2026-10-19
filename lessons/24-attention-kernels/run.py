"""Lesson 24 · timings: naive vs PyTorch SDPA vs our Triton kernels, prefill and decode, Qwen3-8B head shapes.

    uv run -q lessons/24-attention-kernels/run.py            # ~5 min, needs an idle GPU and ~15 GB
    uv run -q lessons/24-attention-kernels/run.py --smoke    # tiny shapes, prints only (checks the script runs)

One attention layer (32 query heads, 8 KV heads, head_dim 128); a full model runs 36 of them.
Writes results/prefill.{md,json}, results/decode.{md,json}, results/attention.png.
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from common.bench import save_table, time_cuda  # noqa: E402
from attention import contiguous_cache, flash_decode, flash_prefill, naive_attention, paged_cache  # noqa: E402

RES = HERE / "results"
dev = "cuda"
HQ, HKV, D = 32, 8, 128
SMOKE = "--smoke" in sys.argv
PREFILL_T = [256, 512] if SMOKE else [512, 1024, 2048, 4096, 8192]
NAIVE_MAX_T = 4096          # the naive score matrix at 8k would be 32 x 8192² x 4 B = 8.6 GB per copy
DECODE_B = [1, 4] if SMOKE else [1, 4, 16]
DECODE_CTX = [1024, 2048] if SMOKE else [1024, 4096, 16384, 32768]
torch.manual_seed(0)


def bench(fn):
    fn()
    torch.cuda.synchronize()
    t1 = time_cuda(fn, warmup=1, iters=3)                      # quick estimate, then ~0.5 s of trials
    return time_cuda(fn, warmup=3, iters=max(5, min(200, int(0.5 / max(t1, 1e-6)))))


def prefill():
    rows = []
    for T in PREFILL_T:
        q = torch.randn(1, HQ, T, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, HKV, T, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, HKV, T, D, device=dev, dtype=torch.bfloat16)
        flops = 4 * HQ * T * T * D / 2                           # QKᵀ and PV, 2 flops per MAC, causal = half
        fns = {"SDPA (PyTorch)": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True),
               "flash_prefill (ours)": lambda: flash_prefill(q, k, v)}
        if T <= NAIVE_MAX_T:
            fns = {"naive (PyTorch)": lambda: naive_attention(q, k, v), **fns}
        for name, fn in fns.items():
            t = bench(fn)
            rows.append({"method": name, "prompt tokens": T, "ms": t * 1e3, "TFLOPS": flops / t / 1e12,
                         "prompt tokens/s (one layer)": T / t})
            print(rows[-1], flush=True)
        del q, k, v
        torch.cuda.empty_cache()
    return rows


def decode():
    rows = []
    for B in DECODE_B:
        for S in DECODE_CTX:
            q = torch.randn(B, HQ, D, device=dev, dtype=torch.bfloat16)
            k = torch.randn(B, S, HKV, D, device=dev, dtype=torch.bfloat16)
            v = torch.randn(B, S, HKV, D, device=dev, dtype=torch.bfloat16)
            lens = torch.full((B,), S, dtype=torch.int32)
            kt, vt = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()   # [B, Hkv, S, D] for PyTorch
            kc, vc, btc, pc = contiguous_cache(k, v)
            kp, vp, btp, pp = paged_cache(k, v, lens, page=16)
            lens_d = lens.to(dev)
            q4 = q[:, :, None]
            kv_bytes = 2 * B * S * HKV * D * 2
            fns = {"naive (PyTorch)": lambda: naive_attention(q4, kt, vt, causal=False),
                   "SDPA (PyTorch)": lambda: F.scaled_dot_product_attention(q4, kt, vt, enable_gqa=True),
                   "ours, 1 split": lambda: flash_decode(q, kc, vc, btc, lens_d, pc, S, n_splits=1),
                   "ours, split-K (flash decoding)": lambda: flash_decode(q, kc, vc, btc, lens_d, pc, S),
                   "ours, paged (16-token pages)": lambda: flash_decode(q, kp, vp, btp, lens_d, pp, S)}
            for name, fn in fns.items():
                t = bench(fn)
                rows.append({"method": name, "batch": B, "context": S, "µs": t * 1e6,
                             "KV read GB/s": kv_bytes / t / 1e9, "KV MB": kv_bytes / 1e6})
                print(rows[-1], flush=True)
            del q, k, v, kt, vt, kc, vc, kp, vp
            torch.cuda.empty_cache()
    return rows


def plot(pre, dec):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    for m in dict.fromkeys(r["method"] for r in pre):
        pts = [(r["prompt tokens"], r["TFLOPS"]) for r in pre if r["method"] == m]
        a.plot(*zip(*pts), "o-", label=m)
    a.set_xscale("log", base=2)
    a.set_xlabel("prompt tokens")
    a.set_ylabel("TFLOPS (causal attention, one layer)")
    a.set_title("Prefill: compute-bound")
    a.legend(fontsize=8)
    Bmax = max(r["batch"] for r in dec)
    for m in dict.fromkeys(r["method"] for r in dec):
        for B, style in ((1, "--"), (Bmax, "-")):
            pts = [(r["context"], r["KV read GB/s"]) for r in dec if r["method"] == m and r["batch"] == B]
            b.plot(*zip(*pts), "o" + style, label=f"{m}, batch {B}")
    from common.gb10 import READ_GBS
    b.axhline(READ_GBS, color="gray", lw=1, ls=":")
    b.annotate(f"read bandwidth, lesson 16 ({READ_GBS:.0f} GB/s)", (DECODE_CTX[0], READ_GBS + 5), fontsize=8, color="gray")
    b.set_xscale("log", base=2)
    b.set_xlabel("context tokens")
    b.set_ylabel("KV cache read GB/s")
    b.set_title("Decode: bandwidth-bound")
    b.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(RES / "attention.png", dpi=120)


def main():
    pre, dec = prefill(), decode()
    if SMOKE:
        print("smoke run OK (nothing saved)")
        return
    save_table(pre, RES / "prefill", "Prefill, one attention layer of Qwen3-8B (causal, batch 1)", floatfmt=".1f")
    save_table(dec, RES / "decode", "Decode, one new token per sequence vs its KV cache (one layer)", floatfmt=".1f")
    plot(pre, dec)


if __name__ == "__main__":
    main()
