"""Lesson 10: an FP32 matmul in CUDA C++, from a naive kernel to a tiled, vectorized one.
Compiles sgemm.cu with nvcc, runs it at 4096^3, and compares every step with cuBLAS."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common.bench import save_table, time_cuda

HERE = pathlib.Path(__file__).parent
BUILD = HERE / "build"
NVCC = "/usr/local/cuda/bin/nvcc"
N = 4096

# What each step changes, plus two numbers computed from the kernel's design (not measured):
#  - FLOP per byte the kernel *requests* from global memory (before L1/L2 caches help)
#  - shared-memory loads per FMA in the inner loop
STEPS = {
    "1_naive":        ("one thread per output; a warp reads 32 different rows (uncoalesced)", 0.25, "-"),
    "2_coalesced":    ("a warp reads 32 neighbouring columns: one wide transaction", 0.25, "-"),
    "3_smem_tiling":  ("32x32 tiles in shared memory, each value reused 32x", 8, "2"),
    "4_blocktile_1d": ("each thread computes 8 outputs; a B value is reused from a register", 16, "1.125"),
    "5_blocktile_2d": ("each thread computes an 8x8 block: an outer product per k step", 32, "0.25"),
    "6_vectorized":   ("128-bit float4 loads/stores, A tile transposed in shared memory", 32, "0.25 (as float4)"),
}


def build():
    BUILD.mkdir(exist_ok=True)
    exe = BUILD / "sgemm"
    subprocess.run([NVCC, "-O3", "-arch=sm_121", "-o", str(exe), str(HERE / "sgemm.cu"), "-lcublas"], check=True)
    return exe


def main():
    exe = build()
    out = subprocess.run([str(exe), str(N)], capture_output=True, text=True, check=True).stdout
    print(out)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "sgemm_output.txt").write_text(out)
    res = {}
    for line in out.splitlines():
        if line.startswith("RESULT"):
            _, name, ms, gflops, err = line.split()
            res[name] = (float(ms), float(gflops), err)

    # cross-check with PyTorch's FP32 matmul (also cuBLAS, TF32 off)
    torch.backends.cuda.matmul.allow_tf32 = False
    a = torch.randn(N, N, device="cuda")
    b = torch.randn(N, N, device="cuda")
    t = time_cuda(lambda: a @ b, warmup=3, iters=20)
    torch_gflops = 2 * N**3 / t / 1e9

    ref = res["cuBLAS"][1]
    rows = []
    for name, (why, intensity, smem) in STEPS.items():
        ms, gflops, err = res[name]
        rows.append({"step": name, "what changed": why, "ms": round(ms, 2), "GFLOPS": round(gflops),
                     "% of cuBLAS": round(100 * gflops / ref, 1),
                     "FLOP/B requested (computed)": intensity, "smem loads per FMA (computed)": smem,
                     "max rel err vs cuBLAS": err})
    rows.append({"step": "cuBLAS (in sgemm.cu)", "what changed": "NVIDIA's tuned kernel", "ms": round(res["cuBLAS"][0], 2),
                 "GFLOPS": round(ref), "% of cuBLAS": 100.0, "FLOP/B requested (computed)": "-",
                 "smem loads per FMA (computed)": "-", "max rel err vs cuBLAS": "0"})
    rows.append({"step": "torch a @ b (FP32)", "what changed": "same cuBLAS, called from PyTorch", "ms": round(t * 1e3, 2),
                 "GFLOPS": round(torch_gflops), "% of cuBLAS": round(100 * torch_gflops / ref, 1),
                 "FLOP/B requested (computed)": "-", "smem loads per FMA (computed)": "-", "max rel err vs cuBLAS": "-"})
    save_table(rows, HERE / "results" / "sgemm_ladder", f"FP32 SGEMM ladder, {N}^3, {torch.cuda.get_device_name(0)}")

    names = list(STEPS) + ["cuBLAS"]
    vals = [res[n][1] / 1000 for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#9aa5b1"] * len(STEPS) + ["#2f6fdf"]
    bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1])
    for bar, v in zip(bars, vals[::-1]):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center")
    ax.set_xlabel("TFLOPS (FP32, CUDA cores)")
    ax.set_title(f"From naive to tiled: FP32 matmul {N}³ on GB10")
    ax.set_xlim(0, max(vals) * 1.15)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "sgemm_ladder.png", dpi=120)
    print(f"\nchart: {HERE / 'results' / 'sgemm_ladder.png'}")


if __name__ == "__main__":
    main()
