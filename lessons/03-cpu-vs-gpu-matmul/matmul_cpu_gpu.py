"""Lesson 03: the same FP32 matrix multiplication on
pure Python -> NumPy on the Grace CPU (20 Arm cores) -> the Blackwell GPU."""
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from common.bench import save_table, time_cuda

HERE = pathlib.Path(__file__).parent
torch.backends.cuda.matmul.allow_tf32 = False  # true FP32 on the GPU, no tensor-core shortcuts yet
rows = []

# 1) Pure Python: three nested loops. Exactly what a matmul IS.
def matmul_python(A, B):
    n, k, m = len(A), len(B), len(B[0])
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0.0
            for p in range(k):
                s += A[i][p] * B[p][j]   # one multiply + one add = 2 FLOPs
            C[i][j] = s
    return C

n = 128
A = np.random.rand(n, n).astype(np.float32)
B = np.random.rand(n, n).astype(np.float32)
t0 = time.perf_counter()
matmul_python(A.tolist(), B.tolist())
t = time.perf_counter() - t0
rows.append({"engine": "pure Python, 1 core", "N": n, "GFLOPS": 2 * n**3 / t / 1e9, "time ms": t * 1e3})
print(f"pure python N={n}: {t:.2f}s")

# 2) NumPy (calls an optimized BLAS library using all CPU cores and Arm SIMD units)
for n in [1024, 4096, 8192]:
    A = np.random.rand(n, n).astype(np.float32)
    B = np.random.rand(n, n).astype(np.float32)
    A @ B  # warmup
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        A @ B
    t = (time.perf_counter() - t0) / reps
    rows.append({"engine": "NumPy BLAS, Grace CPU 20 cores", "N": n, "GFLOPS": 2 * n**3 / t / 1e9, "time ms": t * 1e3})
    print(f"numpy N={n}: {t*1e3:.1f} ms")

# 3) PyTorch on the GPU, plain FP32 (CUDA cores, not tensor cores)
for n in [1024, 4096, 8192, 16384]:
    A = torch.rand(n, n, device="cuda")
    B = torch.rand(n, n, device="cuda")
    t = time_cuda(lambda: A @ B, iters=10)
    rows.append({"engine": "GPU FP32 (CUDA cores)", "N": n, "GFLOPS": 2 * n**3 / t / 1e9, "time ms": t * 1e3})

save_table(rows, HERE / "results" / "cpu_vs_gpu", "FP32 matmul: Python vs CPU vs GPU")

py = rows[0]["GFLOPS"]
cpu = max(r["GFLOPS"] for r in rows if "NumPy" in r["engine"])
gpu = max(r["GFLOPS"] for r in rows if "GPU" in r["engine"])
print(f"\nGPU FP32 is {gpu/cpu:.0f}x the whole CPU, and {gpu/py:,.0f}x pure Python.")
