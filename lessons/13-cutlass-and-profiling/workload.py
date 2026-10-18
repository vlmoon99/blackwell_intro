"""Lesson 13: a small, fixed workload for the profilers (Nsight Systems / Nsight Compute).

Runs the cuBLAS NVFP4 GEMM and our lesson-12 kernel a few times each at 4096^3,
wrapped in NVTX ranges so they are easy to find on the timeline.

    python workload.py              # both
    python workload.py --only ours  # just one (handy for ncu)
"""
import argparse
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch

from common.formats import nvfp4_quantize, to_blocked


def load_lesson12():
    path = ROOT / "lessons/12-fp4-block-scaled-mma/run.py"
    spec = importlib.util.spec_from_file_location("lesson12", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["cublas", "ours", "all"], default="all")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()
    n = args.n

    torch.manual_seed(0)
    A, B = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
    nv_a, nv_b = nvfp4_quantize(A), nvfp4_quantize(B)
    sa_bl, sb_bl = to_blocked(nv_a[1]), to_blocked(nv_b[1])

    if args.only in ("cublas", "all"):
        torch.cuda.nvtx.range_push("cuBLAS NVFP4")
        for _ in range(args.iters):
            torch._scaled_mm(nv_a[0], nv_b[0].T, sa_bl, sb_bl, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()

    if args.only in ("ours", "all"):
        l12 = load_lesson12()
        lib = l12.build()
        a, sa, _, ga = l12.q_nvfp4(A)
        b, sb, _, gb = l12.q_nvfp4(B)
        C = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)
        torch.cuda.nvtx.range_push("ours NVFP4 (lesson 12 v3)")
        for _ in range(args.iters):
            l12.run_gemm(lib, 16, 3, 3, a, b, sa, sb, C, n, n, n, ga * gb)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()


if __name__ == "__main__":
    main()
