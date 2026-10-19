"""Lesson 26 · Step 1: predict throughput vs number of users with the napkin maths of 06.10 (CPU only, instant).

    uv run -q lessons/26-batching-throughput/napkin.py

One decode step serves every running user once. It has to
  - read every weight once            (shared by the whole batch: lesson 16)
  - read each user's KV cache once    (NOT shared: grows with users x context)
  - do 2 FLOPs per weight per user    (+ attention FLOPs, which grow with context)
Step time ~ max(bytes / bandwidth, FLOPs / peak). Tokens/s for all users = users / step time.
Every input below is a measured number from earlier lessons, or the model's config.
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

RES = pathlib.Path(__file__).resolve().parent / "results"

# --- GB10, measured
from common.gb10 import READ_GBS, TFLOPS_8K  # noqa: E402  (measured values, one place)
BW = READ_GBS * 1e9              # read bandwidth, lesson 16
PEAK = {k: v * 1e12 for k, v in TFLOPS_8K.items()}   # 8k matmul, lesson 04
ATTN_PEAK = TFLOPS_8K["BF16"] * 1e12   # attention runs in BF16 (lesson 04 peak)
GPU_MEM_GIB = 121.6             # what CUDA reports on GB10 (unified memory)

# --- Qwen3-8B (config.json)
LAYERS, KV_HEADS, HEAD_DIM, HIDDEN = 36, 8, 128, 4096
KV_BYTES = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2           # K and V, BF16: 147,456 B = 144 KiB per token
LINEAR_PARAMS = 6.95e9 + 151936 * 4096                    # 252 linears + lm_head (embedding: one row, ignored)
WEIGHT_BYTES = {"BF16": 15.1e9, "FP8": 8.3e9, "NVFP4": 5.2e9}   # read per step incl. BF16 lm_head (lesson 19)
WEIGHT_GIB_LOADED = {"BF16": 15.3, "FP8": 8.9, "NVFP4": 6.0}     # vLLM "Model loading took" (lesson 19)

USERS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
CONTEXTS = [1024, 4096]


def step(fmt: str, users: int, ctx: int, kv_bytes: int = KV_BYTES) -> dict:
    """kv_bytes: per token of context; KV_BYTES for a BF16 KV cache, KV_BYTES // 2 for FP8."""
    mem_bytes = WEIGHT_BYTES[fmt] + users * ctx * kv_bytes
    lin_flops = users * 2 * LINEAR_PARAMS
    attn_flops = users * 4 * LAYERS * (32 * HEAD_DIM) * ctx      # QK^T and PV for one new token, 32 query heads
    t_mem = mem_bytes / BW
    t_cmp = lin_flops / PEAK[fmt] + attn_flops / ATTN_PEAK
    t = max(t_mem, t_cmp)
    return {"format": fmt, "context": ctx, "users": users, "step ms": t * 1e3,
            "weights GB": WEIGHT_BYTES[fmt] / 1e9, "KV GB read": users * ctx * kv_bytes / 1e9,
            "bound by": "memory" if t_mem >= t_cmp else "compute",
            "tok/s per user": 1 / t, "tok/s all users": users / t,
            "fits at util 0.45": users * ctx <= capacity(fmt)["KV tokens"]}


def capacity(fmt: str, util: float = 0.45, overhead_gib: float = 3.0, ctx: int = 4096) -> dict:
    """How many users of `ctx` tokens fit in vLLM's KV cache at gpu_memory_utilization=util."""
    kv_gib = util * GPU_MEM_GIB - WEIGHT_GIB_LOADED[fmt] - overhead_gib
    tokens = kv_gib * 2**30 / KV_BYTES
    return {"format": fmt, "gpu_memory_utilization": util, "KV cache GiB": kv_gib,
            "KV tokens": int(tokens), f"users at {ctx} tokens": int(tokens // ctx)}


def limits(fmt: str, ctx: int) -> dict:
    """Two landmarks of the curve.
    - users where the KV cache read per step equals the weight read: past it, users cost more than weights
    - the ceiling for many users: each user adds ctx x KV_BYTES to read and 2 x params FLOPs to do; whichever
      per-user cost is larger sets tokens/s as users -> infinity (the shared weights stop mattering)."""
    kv_user = ctx * KV_BYTES
    t_mem_user = kv_user / BW
    t_cmp_user = 2 * LINEAR_PARAMS / PEAK[fmt] + 4 * LAYERS * 32 * HEAD_DIM * ctx / ATTN_PEAK
    return {"format": fmt, "context": ctx, "KV MB per user": kv_user / 1e6,
            "users where KV read = weight read": WEIGHT_BYTES[fmt] / kv_user,
            "per-user cost": "KV bytes" if t_mem_user > t_cmp_user else "FLOPs",
            "ceiling tok/s (many users)": 1 / max(t_mem_user, t_cmp_user)}


def main():
    RES.mkdir(exist_ok=True)
    rows = [step(f, u, c) for c in CONTEXTS for f in PEAK for u in USERS]
    save_table(rows, RES / "napkin", f"Napkin decode model: Qwen3-8B on GB10 ({READ_GBS:.0f} GB/s; " + " / ".join(f"{v:.0f}" for v in TFLOPS_8K.values()) + " TFLOPS)")
    caps = [capacity(f) for f in PEAK] + [capacity(f, 0.85) for f in PEAK]
    save_table(caps, RES / "napkin_capacity", "KV cache capacity (napkin, BF16 KV cache, 3 GiB overhead assumed)",
               floatfmt=".2f")
    lim = [limits(f, c) for c in (256, 1024, 4096) for f in PEAK]
    save_table(lim, RES / "napkin_limits", "Where the curve bends, and its ceiling (napkin, BF16 KV cache)")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, c in zip(axes, CONTEXTS):
        for f in PEAK:
            pts = [r for r in rows if r["format"] == f and r["context"] == c]
            ax.plot([r["users"] for r in pts], [r["tok/s all users"] for r in pts], "o-", label=f)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("concurrent users")
        ax.set_title(f"napkin, context {c} tokens")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("tokens/s, all users")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(RES / "napkin.png", dpi=120)
    print(json.dumps(lim, indent=1))


if __name__ == "__main__":
    main()
