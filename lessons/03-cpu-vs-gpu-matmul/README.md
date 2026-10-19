# 03 · CPU vs GPU: the same matmul three ways

**Goal:** feel the size of the gap between a CPU and a GPU, using plain FP32 with no tricks.

```bash
uv run -q lessons/03-cpu-vs-gpu-matmul/matmul_cpu_gpu.py
```

## What a matmul is

`C = A @ B` for N×N matrices: every output `C[i][j]` is a dot product of row `i` of A and column `j` of B.

```python
for i in range(N):
    for j in range(N):
        for p in range(N):
            C[i][j] += A[i][p] * B[p][j]    # 1 multiply + 1 add = 2 FLOPs
```

That makes **2·N³ FLOPs** in total. For N = 8192 it's 1.1 trillion operations, and every TFLOPS number in this repo is `2·N³ / time`.

## Results on DGX Spark

| Engine | Best GFLOPS | vs pure Python |
|---|---|---|
| Pure Python loops, 1 core | 0.08 | 1× |
| NumPy (OpenBLAS), Grace CPU, all 20 cores | ~840 | ~10,500× |
| GPU FP32 on CUDA cores | ~19,500 | ~250,000× |

Full table: [cpu_vs_gpu.md](results/cpu_vs_gpu.md).

**The GPU beats all 20 Arm cores by ~23×, and that's before using tensor cores.** Lesson 04 adds tensor cores and gets another 5-18×.

## Why the GPU wins

- **Many more maths units.** 6,144 CUDA cores at ~2.3 GHz, versus 20 CPU cores, each with a few SIMD units.
- **Matmul is embarrassingly parallel.** All N² outputs are independent, so 73,728 threads can each work on their own piece.
- **Reusing data.** Each loaded number of A and B gets used N times. Good kernels (NumPy's BLAS on the CPU, cuBLAS on the GPU) keep tiles of A and B in fast on-chip memory, so the arithmetic intensity is high (lesson 02). You'll write that tiling yourself in lessons 08 and 10.

**Why pure Python is so slow:** every `+` and `*` is a Python object operation. That's ~50 ns of interpreter work for 1 FLOP of real work.

## Go deeper

- **Small sizes are less impressive on the GPU.** At N = 1024 the whole job takes 0.1 ms, and fixed costs (launching the kernel, filling the SMs) matter. GPUs need big work.
- **Layout matters.** `A @ B` ran at ~19 TFLOPS in FP32, but `A @ B.T` only got ~13 in an earlier run. cuBLAS picks a different kernel for a transposed input. Matrix layout (row-major vs column-major, "TN" vs "NN") affects speed everywhere below.
- **Grace in more detail:** the X925 cores have 4×128-bit SVE2 vector units. A well-tuned BLAS (NVIDIA NVPL, Arm Performance Libraries) can beat the OpenBLAS that NumPy ships. Even so, the gap to the GPU stays more than 10×.
