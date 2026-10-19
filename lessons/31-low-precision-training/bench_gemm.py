"""Lesson 31: where can low precision make training faster on GB10? Time the matmuls a training step runs,
in BF16, FP8 and NVFP4 on the tensor cores, with and without the cost of quantizing the operands first.

    uv run -q lessons/31-low-precision-training/bench_gemm.py
"""
from __future__ import annotations

import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from common.bench import save_table, time_cuda  # noqa: E402
from common.formats import nvfp4_quantize, to_blocked  # noqa: E402

dev = "cuda"
M = 32 * 512   # tokens per step in lesson 28/31 (batch 32 x 512)
SHAPES = [     # (name, M, K, N) for y = x W^T with x [M, K], W [N, K]
    ("tiny GPT qkv (d 768)", M, 768, 2304),
    ("tiny GPT gate_up", M, 768, 4096),
    ("tiny GPT down", M, 2048, 768),
    ("Qwen3-8B gate_up (d 4096)", 8192, 4096, 24576),
    ("Qwen3-8B down", 8192, 12288, 4096),
]


def fp8(t):
    s = t.abs().amax().float() / 448.0
    return (t.float() / s).to(torch.float8_e4m3fn), s


def main():
    rows = []
    for name, m, k, n in SHAPES:
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        flops = 2 * m * n * k
        t_bf16 = time_cuda(lambda: x @ w.t(), 5, 20)
        xq, sx = fp8(x)
        wq, sw = fp8(w)
        t_fp8 = time_cuda(lambda: torch._scaled_mm(xq, wq.t(), sx, sw, out_dtype=torch.bfloat16), 5, 20)

        def fp8_full():
            a, sa = fp8(x)
            b, sb = fp8(w)
            return torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.bfloat16)
        t_fp8_q = time_cuda(fp8_full, 3, 10)
        px, bx, gx = nvfp4_quantize(x)
        pw, bw, gw = nvfp4_quantize(w)
        bxb, bwb = to_blocked(bx), to_blocked(bw)
        t_fp4 = time_cuda(lambda: torch._scaled_mm(px, pw.t(), bxb, bwb, out_dtype=torch.bfloat16), 5, 20)

        def fp4_full():   # quantize both operands with lesson 15's PyTorch quantizer, then the FP4 GEMM
            a, ba, _ = nvfp4_quantize(x)
            b, bb, _ = nvfp4_quantize(w)
            return torch._scaled_mm(a, b.t(), to_blocked(ba), to_blocked(bb), out_dtype=torch.bfloat16)
        t_fp4_q = time_cuda(fp4_full, 2, 5)
        rows.append({"matmul": name, "M x K x N": f"{m} x {k} x {n}",
                     "BF16 TFLOPS": flops / t_bf16 / 1e12,
                     "FP8 TFLOPS (GEMM only)": flops / t_fp8 / 1e12,
                     "FP8 incl. quantize": flops / t_fp8_q / 1e12,
                     "NVFP4 TFLOPS (GEMM only)": flops / t_fp4 / 1e12,
                     "NVFP4 incl. PyTorch quantize": flops / t_fp4_q / 1e12,
                     "FP8 / BF16": t_bf16 / t_fp8, "NVFP4 / BF16": t_bf16 / t_fp4})
        print(rows[-1], flush=True)
    save_table(rows, HERE / "results" / "gemm", "Training-shaped matmuls on GB10: speed per format")


if __name__ == "__main__":
    main()
