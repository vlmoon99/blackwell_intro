"""Lesson 24 · correctness: online softmax, then every kernel against an FP32 reference.

    uv run -q lessons/24-attention-kernels/check.py          # ~30 s, < 2 GB of GPU memory

Writes results/online_softmax.md and results/correctness.md (+ .json).
"""
import math
import pathlib
import sys

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from common.bench import save_table  # noqa: E402
from attention import contiguous_cache, flash_decode, flash_prefill, naive_attention, paged_cache  # noqa: E402

RES = HERE / "results"
dev = "cuda"
HQ, HKV, D = 32, 8, 128          # Qwen3-8B attention
torch.manual_seed(0)


# ------------------------------------------------------------------ 1. online softmax, in plain PyTorch
def softmax_two_pass(x):
    m = x.max()
    e = torch.exp(x - m)
    return e / e.sum()


def softmax_online(x, chunk):
    """One pass over the data in chunks. Keep only m (max so far) and l (sum of exp(x - m) so far).
    When a new chunk raises the max, rescale the old sum by exp(m_old - m_new)."""
    m, l = torch.tensor(float("-inf"), dtype=x.dtype), torch.tensor(0.0, dtype=x.dtype)
    for c in x.split(chunk):
        m_new = torch.maximum(m, c.max())
        l = l * torch.exp(m - m_new) + torch.exp(c - m_new).sum()
        m = m_new
    return torch.exp(x - m) / l     # (a real kernel never stores x: it rescales the output accumulator instead)


def online_softmax_demo():
    rows = []
    x = torch.randn(100_000, dtype=torch.float64) * 8
    ref = torch.softmax(x, 0)
    for name, y in [("textbook exp(x) / Σ exp(x), FP32", torch.exp(x.float()) / torch.exp(x.float()).sum()),
                    ("two-pass (subtract max first), FP32", softmax_two_pass(x.float())),
                    ("online, chunks of 1,000, FP32", softmax_online(x.float(), 1000)),
                    ("online, chunks of 64, FP32", softmax_online(x.float(), 64))]:
        err = (y.double() - ref).abs().max().item()
        rows.append({"method": name, "max abs error vs FP64": f"{err:.2e}" if math.isfinite(err) else "nan (overflow)"})
    big = torch.tensor([1000.0, 999.0, 0.0])
    rows.append({"method": "textbook on [1000, 999, 0], FP32",
                 "max abs error vs FP64": str(torch.exp(big) / torch.exp(big).sum())})
    rows.append({"method": "online on [1000, 999, 0], FP32", "max abs error vs FP64": str(softmax_online(big, 1))})
    save_table(rows, RES / "online_softmax", "Softmax three ways (100,000 values, scale 8)")


# ------------------------------------------------------------------ 2-4. kernels vs FP32 reference
def err(a, b):
    return (a.float() - b.float()).abs().max().item()


def ref_attention(q, k, v, causal):
    """FP32 reference through PyTorch's SDPA."""
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal, enable_gqa=True)


def check_kernels():
    rows = []
    for B, T in [(1, 64), (2, 300), (1, 1000)]:   # 300 and 1000: not multiples of the tile size, tests the masks
        q = torch.randn(B, HQ, T, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B, HKV, T, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, HKV, T, D, device=dev, dtype=torch.bfloat16)
        ref = ref_attention(q, k, v, True)
        sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        rows += [
            {"kernel": "naive (PyTorch, BF16 in, FP32 maths)", "case": f"prefill B={B} T={T}", "max abs error": err(naive_attention(q, k, v), ref)},
            {"kernel": "SDPA (PyTorch, BF16)", "case": f"prefill B={B} T={T}", "max abs error": err(sdpa, ref)},
            {"kernel": "flash_prefill (ours, Triton)", "case": f"prefill B={B} T={T}", "max abs error": err(flash_prefill(q, k, v), ref)},
        ]
    for B, S in [(1, 1000), (4, 3000), (3, 5001)]:
        lens = torch.randint(S // 3, S + 1, (B,), dtype=torch.int32)
        lens[0] = S                                            # at least one full-length sequence
        q = torch.randn(B, HQ, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B, S, HKV, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, S, HKV, D, device=dev, dtype=torch.bfloat16)
        ref = torch.stack([ref_attention(q[b:b + 1, :, None], k[b:b + 1, :lens[b]].transpose(1, 2),
                                         v[b:b + 1, :lens[b]].transpose(1, 2), False)[0, :, 0] for b in range(B)])
        lens_d = lens.to(dev)
        kc, vc, btc, pc = contiguous_cache(k, v)
        kp, vp, btp, pp = paged_cache(k, v, lens, page=16)
        case = f"decode B={B} ctx≤{S} (lengths {lens.tolist()})"
        rows += [
            {"kernel": "flash_decode, contiguous cache, 1 split", "case": case,
             "max abs error": err(flash_decode(q, kc, vc, btc, lens_d, pc, S, n_splits=1), ref)},
            {"kernel": "flash_decode, contiguous cache, auto splits", "case": case,
             "max abs error": err(flash_decode(q, kc, vc, btc, lens_d, pc, S), ref)},
            {"kernel": "flash_decode, paged cache (16-token pages, shuffled)", "case": case,
             "max abs error": err(flash_decode(q, kp, vp, btp, lens_d, pp, S), ref)},
        ]
    save_table(rows, RES / "correctness", "Every kernel vs an FP32 reference (random BF16 inputs, Qwen3-8B head shapes)",
               floatfmt=".2e")
    worst = max(r["max abs error"] for r in rows if "naive" not in r["kernel"])
    assert worst < 2e-2, f"kernel error too large: {worst}"
    print(f"all kernels within {worst:.2e} of FP32")


if __name__ == "__main__":
    online_softmax_demo()
    check_kernels()
