# 08 · Tiled matmul in Triton vs cuBLAS

**Goal:** build a matrix multiplication in Triton step by step, from a naive kernel to a tiled, tensor-core, autotuned one, and see how close it gets to NVIDIA's hand-tuned cuBLAS.

```bash
uv run -q lessons/08-triton-matmul/triton_matmul.py     # ~1 minute (autotuning included)
```

## Why tiling: the arithmetic intensity of a tile

A matmul `C = A·B` (M×K times K×N) does `2·M·N·K` FLOPs (06.01). How fast it runs depends on how many FLOPs you get per byte you load (06.10, lesson 02). The ridge on GB10 is ~300-400 FLOP/byte: below that you wait for memory.

- **Naive** (one output per program): to compute one `C[i, j]` you load a row of A and a column of B, 2·K values, and do 2·K FLOPs. That's **0.5 FLOP/byte** in BF16. Hopeless.
- **Tiled**: one program computes a whole `BM × BN` tile of C. It loops over K in steps of BK. Each step loads a `BM × BK` piece of A and a `BK × BN` piece of B and does `2·BM·BN·BK` FLOPs with them:

```
AI of a tile ≈ 2·BM·BN·BK / ((BM·BK + BK·BN) · bytes)  =  BM·BN / (BM + BN)   for BF16
  32 × 32  -> 16 FLOP/byte
 128 × 128 -> 64 FLOP/byte
 128 × 256 -> 85 FLOP/byte
```

Every loaded value is reused BN (or BM) times. The remaining gap to ~370 FLOP/byte is closed by the **L2 cache**: neighbouring tiles load the same pieces of A and B, so most loads hit L2 instead of DRAM. That's why the program order below matters.

## The kernel

```python
@triton.jit
def matmul_kernel(a, b, c, ..., BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    pid_m, pid_n = ...                                     # which output tile (see "grouped order")
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = a + rm[:, None] * sam + rk[None, :] * sak     # [BM, BK] tile of A
    b_ptrs = b + rk[:, None] * sbk + rn[None, :] * sbn     # [BK, BN] tile of B
    acc = tl.zeros((BM, BN), dtype=tl.float32)             # FP32 accumulator (06.07)
    for k in range(0, tl.cdiv(K, BK)):
        x = tl.load(a_ptrs, mask=...)
        y = tl.load(b_ptrs, mask=...)
        acc = tl.dot(x, y, acc)                            # -> tensor cores
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=...)
```

`tl.dot` on two 2-D tiles is the line that uses the tensor cores. Everything else is moving data.

## Results

All results: [results/](results/). Each kernel is checked against PyTorch first (max relative error ≤ 3.9e-3, one BF16 rounding).

**The build-up, 2048³ BF16** ([buildup.md](results/buildup.md)):

| Step | Tile AI (FLOP/byte) | TFLOPS |
|---|---|---|
| 1 naive: one output per program, CUDA cores | ~0.5 | 0.1 |
| 2 register tile 32×32, CUDA cores | 16 | 2.9 |
| 3 `tl.dot` tile 128×128×64, tensor cores | 64 | 77.5 |
| 4 + grouped program order | 64 | 75.6 |
| 5 + autotuning | – | **88.0** |
| cuBLAS (`torch.matmul`) | – | 84.4 |

**Program order at 8192³** ([grouping.md](results/grouping.md)), same 128×128×64 kernel:

| Order | TFLOPS |
|---|---|
| row-major (`GROUP_M = 1`) | 31.1 |
| grouped (`GROUP_M = 8`) | **88.5** (2.8×) |

**Autotuned Triton vs cuBLAS** ([vs_cublas.md](results/vs_cublas.md)):

![vs cublas](results/vs_cublas.png)

| Shape M×N×K | Kind | Triton | cuBLAS | Triton % of cuBLAS | Tile picked (BM×BN×BK, warps, stages) |
|---|---|---|---|---|---|
| 512³ | square | 15.1 | 40.9 | **37%** | 128×64×64, 4, 4 |
| 1024³ | square | 58.0 | 65.3 | 89% | 128×128×32, 4, 4 |
| 2048³ | square | 88.2 | 90.2 | 98% | 128×128×32, 4, 4 |
| 4096³ | square | 100.8 | 92.4 | 109% | 128×128×32, 4, 4 |
| 8192³ | square | 97.0 | 98.6 | 98% | 128×256×64, 8, 3 |
| 1×12288×4096 | decode, 1 token | 0.3 | 0.2 | 113% | 128×128×32, 4, 4 |
| 16×12288×4096 | decode, 16 tokens | 4.0 | 3.9 | 102% | 128×128×32, 4, 4 |
| 128×12288×4096 | small batch | 31.1 | 29.7 | 105% | 128×128×32, 4, 4 |
| 4096×12288×4096 | prefill | 101.8 | 94.5 | 108% | 128×128×32, 4, 4 |

**Fused bias + SiLU epilogue**, N = 12288, K = 4096 ([epilogue.md](results/epilogue.md)), TFLOPS including the epilogue:

| M | torch `silu(x@w + bias)`, 3 kernels | torch `silu(addmm)`, 2 kernels | Triton, 1 fused kernel |
|---|---|---|---|
| 128 | 27.0 | 28.2 | 30.0 |
| 4096 | 64.2 | 76.3 | **104.7** |

## What you're seeing

**1. Tensor cores are the 27× step.** Going from a CUDA-core register tile (2.9 TFLOPS) to `tl.dot` on a 128×128 tile (77.5 TFLOPS) is the biggest jump in the table. Tiling on CUDA cores alone already helps ~30× over naive, but CUDA cores top out around 18-20 TFLOPS even when perfect (FP32 in lessons 03 and 04). To get further you need the tensor cores, and the tensor cores need tiles.

**2. Program order is free speed.** At 8192³, the same kernel is **2.8× faster** (31.1 → 88.5 TFLOPS) just by changing which tile each program works on. In row-major order, the programs running at the same time all work on tiles in one row of C. They share a piece of A, but each needs a *different* column block of B, so over the K loop the whole of B (8192 × 8192 × 2 bytes = 128 MiB) streams through a 24 MiB L2 and is evicted before the next row of tiles reuses it. Grouped order walks `GROUP_M = 8` rows of tiles down together, so the A and B pieces in flight overlap and most loads hit L2. At 2048³ the matrices are only 8 MiB each and nearly fit in L2 anyway, so grouping doesn't help there: 77.5 → 75.6, within the run-to-run noise (an earlier run measured 71.2 → 75.4).

**3. Triton matches cuBLAS from 2048³ up.** About 60 lines of Python reach 98-109% of cuBLAS on big squares and LLM-shaped matmuls, and the best plain-matmul number in the lesson is Triton's: 101.8 TFLOPS on the 4096-token prefill shape. Two reasons it can beat cuBLAS here:
- **sm_121 is new.** cuBLAS's GB10 kernels are less tuned than its datacenter ones (lesson 04 saw the same with MXFP8).
- **The autotuner tunes for this exact shape and chip**, while cuBLAS uses heuristics to pick from a fixed list.

**4. Small problems are where cuBLAS wins (512³: 37%).** A 512³ matmul is only 0.27 GFLOP, about 7 µs of work. With 128×64 tiles that's just 32 programs for 48 SMs, so a third of the chip sits idle, and Triton's Python launch overhead (lesson 07) is as big as the work itself. cuBLAS has hand-picked small-problem kernels (smaller tiles, split-K) and a C++ launch path. For small shapes, use smaller tiles or let cuBLAS do it.

**5. Decode is memory-bound for everyone.** At M = 1 and 16, Triton and cuBLAS are equal: both just stream the 100 MB weight (06.10), and 0.3 TFLOPS is the memory wall, not the maths. A matmul kernel can't help much there. What helps is fewer bytes (quantization, Part 7) or more tokens per weight read (batching, lesson 26; speculative decoding, lesson 27).

**6. Fusion helps when the output is big.** At M = 4096 the output C is 4096 × 12288 × 2 bytes = 100 MB. Unfused PyTorch writes it, reads it back for the bias, writes it, reads it for SiLU, and writes it again. The fused kernel adds bias and SiLU while the tile is still in registers and writes C once: **104.7 vs 76.3 TFLOPS, 1.4× faster than `silu(addmm)`** and 1.6× faster than the 3-kernel version. At M = 128 the output is small, so the gain is small (30.0 vs 28.2). This is how FlashAttention, fused MoE kernels and quantized GEMMs with fused dequantization get their speed (Part 8).

## What `tl.dot` becomes on GB10

The script dumps the PTX and the machine code (SASS) of the 128×128×64 kernel: [matmul_128x128x64.ptx](results/matmul_128x128x64.ptx), [matmul_128x128x64.sass](results/matmul_128x128x64.sass), summary in [inside.md](results/inside.md).

| What | Found |
|---|---|
| PTX target | `sm_121a` |
| Tensor-core instruction (PTX) | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` |
| Machine code (SASS) | `HMMA.16816.F32.BF16`, 128 per K step per warp |
| Shared → registers | `LDSM` (ldmatrix), 32 |
| Global → shared | `LDGSTS` (`cp.async`, asynchronous copy), 48 |
| Registers / spills / shared memory | 255 / 0 / 64 KB |

What this means:

- **GB10 uses warp-level `mma.sync`.** Each of the 4 warps owns a 64×64 piece of the 128×128 tile, and each HMMA computes a 16×8 output from a 16×16 slice of K. (64/16) × (64/8) × (64/16) = **128 HMMAs** per BK = 64 step, which is exactly the count in the SASS. This is the same instruction family as Ampere (A100) and consumer Blackwell (RTX 50xx), with Blackwell's data types added.
- **It does not use `tcgen05` or tensor memory (TMEM).** Those are the datacenter Blackwell (sm_100: B200, GB200) instructions, where one thread issues a big MMA for the whole CTA into dedicated tensor memory. GB10 is sm_121 and doesn't have them (lesson 01). So "Blackwell" kernels written for B200 don't run here, and you'll write `mma.sync` by hand in lesson 11.
- **Data moves the Ampere way.** `cp.async` copies tiles from global memory into shared memory without going through registers, `num_stages = 3` keeps 3 tiles in flight (software pipelining: load step k+2 while computing step k), and `ldmatrix` (`LDSM`) loads shared memory into the register layout the HMMAs want. Triton didn't use TMA (`cp.async.bulk.tensor`) for this kernel.
- **255 registers, the maximum.** The 128×128 FP32 accumulator alone is 128·128 / 128 threads = 128 registers per thread. A bigger tile would spill, which is why 128×256 needs 8 warps.

## Go deeper

- **The autotuner's choices:** from 1024³ up it mostly picked 128×128 with BK = 32 and 4 stages: smaller K steps with deeper pipelining. At 8192³ it picked 128×256×64 with 8 warps and 3 stages. For 1 and 16 tokens an earlier run picked BM = 16, the smallest tile `tl.dot` allows, so it doesn't waste most of the tile on padding rows. This run picked 128×128 there too, at the same speed: at M = 1 and 16 the time is spent reading the weight, not on the padded maths (point 5).
- **Shared memory limits the tile.** Each buffered K step holds `(BM·BK + BK·BN) · 2` bytes, which is 32 KB for 128×128×64. The compiled kernel uses 64 KB with `num_stages = 3`: Triton keeps `num_stages − 1` steps in shared memory while the current one is in registers. GB10 has ~100 KB per SM (lesson 01), so 128×256×64 with 3 stages (96 KB) just fits, and anything bigger fails to compile. The autotuner silently skips configs that don't fit.
- **Split-K and stream-K:** for shapes with small M·N but big K (few output tiles, too few programs to fill 48 SMs), you split K across programs and add the partial results. cuBLAS does this automatically. Our kernel doesn't, which is part of the gap at 512³.
- **Persistent kernels:** launch exactly one program per SM and let each loop over many tiles. That saves launch overhead and allows overlapping one tile's epilogue with the next tile's loads. Triton's tutorial 09 shows it.
- **Next:** lesson 09 feeds `tl.dot_scaled` with FP8 and block-scaled FP4. Lesson 10 writes this same tiling in CUDA C++, so you see every piece Triton did for you.
- **Triton matmul tutorial:** https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
