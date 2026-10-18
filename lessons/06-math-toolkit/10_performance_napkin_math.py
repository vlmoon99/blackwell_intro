"""Lesson 06 · Chapter 10: Performance napkin maths.

(a) Parameter counts from public model configs (checked against the published totals).
(b) Decode speed upper bound (tokens/s) on 1 Spark and on 2 Sparks with tensor parallel.
(c) KV-cache size and how many 32k-token conversations fit.
(d) Measured: a GEMV-like BF16 matmul (decode) -> real GB/s vs the bandwidth model,
    then a batch sweep to find where decode turns compute-bound.

    uv run -q lessons/06-math-toolkit/10_performance_napkin_math.py
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn.functional as F

from common.bench import gpu_name, save_table, time_cuda

OUT = pathlib.Path(__file__).resolve().parent / "results"

BW = 217e9                 # measured, lesson 02
PEAK = {"BF16": 84e12, "FP8": 167e12, "NVFP4": 296e12}   # measured, lesson 04
BYTES = {"BF16": 2.0, "FP8": 1.0, "NVFP4": 0.5625}       # NVFP4: 4 bits + FP8 scale per 16
USABLE = 115e9             # assumed usable memory per Spark for one job
AR_LATENCY = 20e-6         # ASSUMED all-reduce latency over the CX7 link (try 10-30 µs)
LINK_BW = 25e9             # CX7 200 Gb/s = 25 GB/s (spec)

# Public configs. MoE fields: experts, active, moe_ff.
MODELS = {
    "Qwen3-8B": dict(L=36, d=4096, hq=32, hkv=8, hd=128, ff=12288, V=151936, tied=False,
                     published="8.2B"),
    "Qwen3-30B-A3B": dict(L=48, d=2048, hq=32, hkv=4, hd=128, V=151936, tied=False,
                          experts=128, active=8, moe_ff=768, published="30.5B total / 3.3B active"),
    "Llama-3-70B": dict(L=80, d=8192, hq=64, hkv=8, hd=128, ff=28672, V=128256, tied=False,
                        published="70.6B"),
}


def count(c):
    d, hd = c["d"], c["hd"]
    attn = d * c["hq"] * hd + 2 * d * c["hkv"] * hd + c["hq"] * hd * d
    norms = 2 * d + 2 * hd  # two RMSNorms + Qwen3's q/k norms (tiny)
    if "experts" in c:
        expert = 3 * d * c["moe_ff"]
        router = d * c["experts"]
        mlp_total = c["experts"] * expert + router
        mlp_active = c["active"] * expert + router
    else:
        mlp_total = mlp_active = 3 * d * c["ff"]
    emb = c["V"] * d
    head = 0 if c["tied"] else c["V"] * d
    total = c["L"] * (attn + mlp_total + norms) + emb + head + d
    active = c["L"] * (attn + mlp_active + norms) + emb + head + d
    # bytes actually read per decoded token: every active matrix + the LM head,
    # but only ONE row of the embedding table
    read = c["L"] * (attn + mlp_active + norms) + (head if not c["tied"] else emb) + d
    return dict(attn=c["L"] * attn, mlp_total=c["L"] * mlp_total, emb=emb + head,
                total=total, active=active, read_per_token=read)


def kv_bytes_per_token(c, kv_bytes=2):
    return 2 * c["L"] * c["hkv"] * c["hd"] * kv_bytes


def part_a():
    rows = []
    for name, c in MODELS.items():
        p = count(c)
        rows.append({"model": name,
                     "attention": f"{p['attn'] / 1e9:.2f} B",
                     "MLP / experts": f"{p['mlp_total'] / 1e9:.2f} B",
                     "embed + LM head": f"{p['emb'] / 1e9:.2f} B",
                     "total (computed)": f"{p['total'] / 1e9:.2f} B",
                     "active / token": f"{p['active'] / 1e9:.2f} B",
                     "published": c["published"]})
    save_table(rows, OUT / "10_param_counts", "(a) Parameter counts from config (computed)")


def decode_tps(c, fmt, ctx, tp=1):
    """Upper bound: (weights read + KV read) / bandwidth, + all-reduce latency for TP."""
    p = count(c)
    weight_b = p["read_per_token"] * BYTES[fmt]
    kv_b = kv_bytes_per_token(c) * ctx  # BF16 KV cache
    t_mem = (weight_b + kv_b) / tp / BW
    t_comm = 0.0
    if tp > 1:
        msg = c["d"] * 2  # one BF16 hidden vector per all-reduce
        steps = 2 * (tp - 1)
        t_comm = 2 * c["L"] * (steps * AR_LATENCY / 2 + 2 * (tp - 1) / tp * msg / LINK_BW)
    return 1 / (t_mem + t_comm), t_comm


def part_b():
    rows = []
    for name, c in MODELS.items():
        p = count(c)
        for fmt in BYTES:
            fits1 = p["total"] * BYTES[fmt] < USABLE
            fits2 = p["total"] * BYTES[fmt] / 2 < USABLE
            row = {"model": name, "format": fmt,
                   "weights": f"{p['total'] * BYTES[fmt] / 1e9:.0f} GB"}
            for ctx in [4096, 32768]:
                t1, _ = decode_tps(c, fmt, ctx, 1)
                t2, comm = decode_tps(c, fmt, ctx, 2)
                row[f"1 Spark @{ctx // 1024}k"] = f"{t1:.0f}" if fits1 else "doesn't fit"
                row[f"2 Sparks TP=2 @{ctx // 1024}k"] = f"{t2:.0f}" if fits2 else "doesn't fit"
            row["TP comm/token"] = f"{comm * 1e3:.2f} ms"
            rows.append(row)
    save_table(rows, OUT / "10_decode_bound",
               f"(b) Decode upper bound, tokens/s for 1 user (computed: BW {BW / 1e9:.0f} GB/s measured, "
               f"BF16 KV cache, all-reduce latency {AR_LATENCY * 1e6:.0f} µs ASSUMED)")


def part_c():
    rows = []
    for name, c in MODELS.items():
        p = count(c)
        kv = kv_bytes_per_token(c)
        free = USABLE - p["total"] * BYTES["NVFP4"]
        per_seq = kv * 32768
        rows.append({"model": name,
                     "KV bytes/token": f"{kv / 1024:.0f} KiB",
                     "KV per 1k tokens": f"{kv * 1000 / 1e9:.3f} GB",
                     "KV per 32k sequence": f"{per_seq / 1e9:.2f} GB",
                     "free after NVFP4 weights": f"{free / 1e9:.0f} GB",
                     "max 32k seqs (BF16 KV)": int(free // per_seq),
                     "max 32k seqs (FP8 KV)": int(free // (per_seq / 2))})
    save_table(rows, OUT / "10_kv_cache", "(c) KV cache (computed, 1 Spark, ~115 GB usable assumed)")


def part_e(mfu=0.5):
    """Compute-bound estimates: prefill (time to first token) and training time."""
    q8, moe = count(MODELS["Qwen3-8B"]), count(MODELS["Qwen3-30B-A3B"])
    cases = [
        ("TTFT, Qwen3-8B, 4k-token prompt", "BF16", 2 * q8["active"] * 4096),
        ("TTFT, Qwen3-8B, 4k-token prompt", "NVFP4", 2 * q8["active"] * 4096),
        ("TTFT, Qwen3-30B-A3B, 4k-token prompt", "NVFP4", 2 * moe["active"] * 4096),
        ("Pre-train 0.6B from scratch, Chinchilla 12B tokens (6·N·D)", "BF16", 6 * 0.6e9 * 12e9),
        ("Full fine-tune 0.6B on 100M tokens (6·N·D)", "BF16", 6 * 0.6e9 * 100e6),
        ("LoRA fine-tune Qwen3-8B on 100M tokens (≈4·N·D)", "BF16", 4 * q8["active"] * 100e6),
    ]
    rows = []
    for name, fmt, flops in cases:
        t = flops / (mfu * PEAK[fmt])
        human = f"{t:.2f} s" if t < 120 else f"{t / 3600:.1f} h" if t < 3 * 86400 else f"{t / 86400:.1f} days"
        rows.append({"job": name, "format": fmt, "FLOPs": "{:.2f}×10^{}".format(*(lambda m, e: (float(m), int(e)))(*f"{flops:.2e}".split("e"))), "time at 50% MFU": human})
    save_table(rows, OUT / "10_compute_bound",
               f"(e) Compute-bound jobs (computed, MFU {mfu:.0%} ASSUMED, peaks measured in lesson 04)")


def part_d():
    torch.manual_seed(0)
    K = 4096
    N = 4 * 4096 * 22                                 # ~2.95 GB of BF16 weights
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    wbytes = W.numel() * 2
    rows = []
    for M in [1, 8, 32, 128, 256, 512, 1024, 2048]:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        t = time_cuda(lambda: F.linear(x, W), warmup=5, iters=30)
        flops = 2 * M * K * N
        moved = wbytes + (M * K + M * N) * 2
        model_t = max(moved / BW, flops / PEAK["BF16"])
        rows.append({"batch M (tokens)": M,
                     "time (measured)": f"{t * 1e3:.2f} ms",
                     "GB/s (measured)": f"{moved / t / 1e9:.0f}",
                     "TFLOPS (measured)": f"{flops / t / 1e12:.1f}",
                     "tokens/s if W were the whole model": f"{M / t:,.0f}",
                     "roofline prediction": f"{model_t * 1e3:.2f} ms",
                     "bound": "memory" if moved / BW > flops / PEAK["BF16"] else "compute"})
        del x
    crossover = PEAK["BF16"] / (2 * BW / BYTES["BF16"])
    save_table(rows, OUT / "10_gemv_batch_sweep",
               f"(d) y = x @ Wᵀ, W = {N}×{K} BF16 ({wbytes / 1e9:.2f} GB). "
               f"Predicted crossover batch B* = peak / (2·BW/bytes) = {crossover:.0f}")
    del W
    torch.cuda.empty_cache()
    return crossover


if __name__ == "__main__":
    print(f"GPU: {gpu_name()}")
    part_a()
    part_b()
    part_c()
    part_e()
    b_star = part_d()
    (OUT / "10_assumptions.json").write_text(json.dumps(
        {"bandwidth_GBps_measured": BW / 1e9, "peak_TFLOPS_measured": {k: v / 1e12 for k, v in PEAK.items()},
         "bytes_per_param": BYTES, "usable_GB_assumed": USABLE / 1e9,
         "allreduce_latency_us_assumed": AR_LATENCY * 1e6, "link_GBps_spec": LINK_BW / 1e9,
         "crossover_batch_bf16": b_star}, indent=2))
