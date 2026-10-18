# 10 · CUDA C++: from a naive matmul to a tiled one

**Goal:** write an FP32 matmul in CUDA C++ six times, each one faster, and see *why* each change helps. We go from 1% of cuBLAS to ~80%, without tensor cores.

```bash
uv run -q lessons/10-cuda-matmul-tiling/run.py     # compiles sgemm.cu with nvcc, runs 4096³
```

![ladder](results/sgemm_ladder.png)

| Step | What changed | GFLOPS | % of cuBLAS | FLOP per byte requested (computed) |
|---|---|---|---|---|
| 1 naive | one thread per output, warp reads 32 different rows | 222 | 1.3% | 0.25 |
| 2 coalesced | warp reads 32 neighbouring columns | 1,106 | 6.4% | 0.25 |
| 3 shared-memory tiling | 32×32 tiles, each value reused 32× | 1,864 | 10.8% | 8 |
| 4 1-D register blocking | each thread computes 8 outputs | 6,234 | 36% | 16 |
| 5 2-D register blocking | each thread computes an 8×8 block | 10,015 | 58% | 32 |
| 6 vectorized | 128-bit `float4` loads, A tile transposed | **13,511** | **78%** | 32 |
| cuBLAS SGEMM | NVIDIA's tuned kernel | 17,282 | 100% | |

Results: [sgemm_ladder.md](results/sgemm_ladder.md), raw output: [sgemm_output.txt](results/sgemm_output.txt). Every kernel's output is checked against cuBLAS, and cuBLAS itself is spot-checked against an FP64 CPU dot product (max relative error ~1e-6). At 4096³ our kernels match cuBLAS **bit for bit**: they all add the products in the same `k` order with fused multiply-adds (→ 06.07: float addition isn't associative, so the same order gives the same bits).

## CUDA in eight lines

```cpp
__global__ void k(int N, const float* A, const float* B, float* C) {  // runs on the GPU
    int col = blockIdx.x * blockDim.x + threadIdx.x;    // which thread am I?
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    ...
}
cudaMalloc(&A, bytes);  cudaMemcpy(A, hostA, bytes, cudaMemcpyHostToDevice);
k<<<dim3(N/32, N/32), dim3(32, 32)>>>(N, A, B, C);       // launch a grid of 32×32-thread blocks
```

- **Grid → blocks → threads.** A *block* (up to 1,024 threads) runs on one SM and can share *shared memory*. Blocks are independent; the GPU spreads them over its 48 SMs.
- **Warps.** The SM runs threads in groups of 32 that execute the same instruction. Almost every performance rule is about what the 32 threads of a warp do together.
- **Memory.** `cudaMalloc` + `cudaMemcpy` is the classic, portable way. On GB10 the CPU and GPU share the same memory (lesson 01), so `cudaMallocManaged` (one pointer for both sides, no copies) works well too. We use the classic way so the code runs on any NVIDIA GPU.
- **Timing.** `cudaEventRecord` before and after, then `cudaEventElapsedTime`: GPU-side timestamps, the same as `common/bench.py` does from Python.
- **Errors.** Kernel launches don't return errors. Check `cudaGetLastError()` after them (the `CK(...)` macro in `sgemm.cu`).

## What you're seeing

**1. Naive (1%): memory access pattern is everything.** `threadIdx.x` picks the *row*, so the 32 threads of a warp read 32 different rows of A, 16 KB apart. Each needs its own memory transaction.

**2. Coalesced (5×): swap two lines.** Now `threadIdx.x` picks the *column*. The 32 threads read 32 neighbouring floats of B (one 128-byte transaction) and all read the *same* element of A (a broadcast). Same maths, 5× faster.

**3. Shared-memory tiling (1.7×): reuse.** Each 32×32 block loads a 32×32 tile of A and B into shared memory once, then each value is used 32 times. FLOP per byte requested from global memory goes from 0.25 to 8. It gains less than you'd expect, because the inner loop now does **2 shared-memory loads per FMA**, and shared memory has become the bottleneck.

**4. 1-D register blocking (3.4×): registers are faster than shared memory.** Each thread computes 8 outputs in a column. It loads one value of B into a register and reuses it 8 times: 1.125 shared loads per FMA.

**5. 2-D register blocking (1.6×): the outer product.** Each thread computes an 8×8 block of C. Per `k` step it loads 8 values of A and 8 of B, then does 64 FMAs: 0.25 loads per FMA. A block of 256 threads now covers 128×128 outputs, and requested intensity doubles to 32 FLOP/B.

**6. Vectorized (1.35×): fewer instructions.** `float4` moves 16 bytes per load instruction instead of 4. Transposing the A tile in shared memory lets the inner loop read A with `float4` too. The maths didn't change; the number of non-FMA instructions did.

The pattern is the roofline (lesson 02, → 06.10) applied at every level of the memory hierarchy: **DRAM → L2 → shared memory → registers**. Each step raises the reuse at one level, until the FMA units are the limit.

## Why "FLOP per byte requested" isn't the DRAM number

The column counts bytes the kernel *asks* for from global memory. The 24 MiB L2 cache catches most repeated requests, so real DRAM traffic is lower, especially for steps 1-3. Measuring true DRAM bytes needs Nsight Compute (lesson 13). The column still explains the ladder: requests that miss nothing still cost instructions and L1/L2 bandwidth.

## Go deeper

- **The last 20%.** cuBLAS adds *warp tiling* (a level between block and thread, so each warp works on a compact patch), double buffering of shared memory, and auto-tuned tile sizes. Simon Boehm's write-up reaches ~90% of cuBLAS this way: https://siboehm.com/articles/22/CUDA-MMM
- **The FP32 ceiling:** cuBLAS reaches ~18 TFLOPS on the CUDA cores (lessons 03 and 04). Tensor cores do ~5× that in BF16. Lesson 11 does this same exercise with tensor cores.
- **Same idea in Triton:** lesson 08 writes the tiled matmul in ~30 lines of Python; Triton does steps 2-6 for you. CUDA is where you see what it automated.
- **Bank conflicts:** shared memory has 32 banks of 4 bytes. If two threads of a warp touch the same bank (different addresses), the accesses serialize. Transposing or padding tiles avoids it, and lesson 11 pads its tiles for this reason.
- **CUDA C++ Programming Guide:** https://docs.nvidia.com/cuda/cuda-c-programming-guide/
