# 11 · Tensor cores by hand: WMMA → `mma.sync` PTX

**Goal:** drive the tensor cores yourself. Write a BF16 GEMM with NVIDIA's WMMA API, then with raw PTX instructions (`mma.sync`, `ldmatrix`, `cp.async`), then switch it to FP8. Compare with cuBLAS, read the machine code, and confirm which tensor-core instructions GB10 actually has.

```bash
uv run -q lessons/11-tensor-cores-mma/run.py     # compiles hgemm.cu for sm_121a, runs 4096³ and 8192³
```

![tensor cores](results/tensor_core_gemm.png)

| # | Kernel | TFLOPS 4096³ | TFLOPS 8192³ | % of cuBLAS (8192³) |
|---|---|---|---|---|
| 1 | WMMA, fragments from global memory | 5.4 | (skipped) | |
| 2 | WMMA + shared-memory tiles | 39.0 | 29.5 | 31% |
| 3 | PTX `mma.sync` + `ldmatrix` + `cp.async`, no overlap | 40.1 | 29.8 | 32% |
| 4 | + 2-stage pipeline (double buffering) | 44.9 | 29.7 | 32% |
| 5 | + grouped block order (L2 reuse) | 62.8 | **65.8** | **70%** |
| 6 | the same kernel in **FP8** (`mma.sync` `.e4m3`, k32) | 118.5 | **131.9** | 141% of BF16 |
| | cuBLAS BF16 | 73.3 (torch: 95.9) | 93.6 | 100% |
| | cuBLASLt FP8 (`torch._scaled_mm`) | 180.2 | 196.1 | 209% of BF16 |

Results: [tensor_core_gemm.md](results/tensor_core_gemm.md), raw output: [gemm_output.txt](results/gemm_output.txt). Every BF16 kernel matches cuBLAS **bit for bit** (same FP32 accumulation order inside the tensor core). The FP8 kernel is checked against cuBLAS BF16 run on the same FP8 values converted to BF16 (exact), max relative error 7e-8. At 4096³ the cuBLAS call inside our program ran slower than the same cuBLAS called from PyTorch (73 vs 96 TFLOPS), so use the 8192³ column for comparisons.

## How a tensor core sees a matmul

A tensor-core instruction is **warp-wide**: the 32 threads of a warp cooperate on one small matrix multiply. On GB10 the BF16 instruction is

```
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32   D[16×8] = A[16×16] · B[16×8] + C[16×8]
```

That's 16·8·16 = 2,048 multiply-adds per instruction, versus 1 per thread for an FMA. No thread holds a whole matrix: each holds a few registers, called a **fragment**. Lane `l` has `g = l / 4` (0-7) and `t = l % 4` (0-3):

```
A (16×16 BF16, row-major): 4 registers × 2 values      C/D (16×8 FP32): 4 registers
               k: 0-1  2-3  4-5  6-7 | 8-9 ... 14-15                  n: 0-1  2-3  4-5  6-7
  row 0   (g=0)   T0   T1   T2   T3  | T0  ...  T3          row 0      T0   T1   T2   T3
  row 1   (g=1)   T4   T5   T6   T7  | T4  ...  T7          row 1      T4   T5   T6   T7
   ...                 a0            |      a2               ...       c0,c1
  row 7   (g=7)   T28  T29  T30  T31 | T28 ... T31          row 7      T28  ...
  row 8           T0   T1   T2   T3  | T0  ...  T3          row 8      T0   T1   T2   T3
   ...                 a1            |      a3               ...       c2,c3
  row 15          T28  T29  T30  T31 | T28 ... T31          row 15     T28  ...

B (16×8 BF16, "col" = stored as B[n][k]): b0 holds k = 2t, 2t+1 and b1 holds k = 2t+8, 2t+9, both for column n = g
```

Getting data into those exact registers is most of the work. **`ldmatrix`** does it in one instruction: each of the 32 lanes passes the address of one 16-byte row in shared memory, and the hardware shuffles the 8×8 tiles into the fragment layout above. Our kernel uses `ldmatrix.x4` (four 8×8 tiles: one whole A fragment, or B fragments for two n8 tiles).

## The kernels

All compute `C[M,N] = A[M,K] · B[N,K]ᵀ` with FP32 accumulation, in the "TN" layout (both operands K-major, lesson 04).

| # | Kernel | Idea |
|---|---|---|
| 1 | `wmma_naive` | WMMA API (`nvcuda::wmma`, 16×16×16): each warp owns a 16×16 tile and loads fragments straight from global memory |
| 2 | `wmma_smem` | 128×128 block tile, 128×32 slices of A and B staged in shared memory, 8 warps × (64×32) each |
| 3 | `mma_ldmatrix` | Same tiling, but raw PTX: `cp.async` copies global → shared, `ldmatrix.x4` loads fragments, `mma.sync.m16n8k16` multiplies |
| 4 | `mma_pipelined` | Double buffering: while the warps compute K-tile `t`, `cp.async` is already copying tile `t+1` |
| 5 | `mma_swizzled` | Same kernel, but blocks are numbered in groups of 8 row panels, so the B panels they share stay in L2 |
| 6 | `mma_fp8` | The same kernel in bytes: 32 bytes of K is 16 BF16 or 32 FP8 values, so the FP8 version uses `mma.sync.m16n8k32.e4m3.e4m3` |

The shared-memory rows are padded from 64 to 80 bytes. Then the 8 row addresses one `ldmatrix` phase reads fall in 8 different groups of banks: no bank conflicts (lesson 10, Go deeper).

## What you're seeing

**1. WMMA from global memory is slow (5 TFLOPS).** The tensor cores are fast enough that feeding them is the whole problem. Each warp re-reads A and B from global memory with no reuse.

**2. Shared-memory tiles: 7× (39 TFLOPS).** The same tiling idea as lesson 10, one level up. A 128×128 block loads each slice of A and B once, and 8 warps reuse it.

**3. Raw PTX matches WMMA.** `mma.sync` + `ldmatrix` is what WMMA compiles to anyway (see the SASS below). PTX gives you control: byte-level layouts, `cp.async`, and FP8, which WMMA doesn't offer.

**4. Double buffering helps a bit at 4096³ (+12%)**, by overlapping the global → shared copy of tile `t+1` with the maths on tile `t`. **Deeper is not better here:** 3 or 4 stages need 60-80 KB of shared memory per block, so only 1 block fits on an SM instead of 2, and speed *drops* by ~37% ([pipeline_sweep.md](results/pipeline_sweep.md)). Occupancy and pipeline depth compete for the same 100 KB.

| stages | shared memory / block | blocks per SM | TFLOPS 4096³ |
|---|---|---|---|
| 2 | 40 KB | 2 | 44.7 |
| 3 | 60 KB | 1 | 28.1 |
| 4 | 80 KB | 1 | 27.9 |

**5. Block order: 2.2× at 8192³ from changing only which block runs where.** Kernels 2-4 *drop* from 4096³ to 8192³. With the default order, blocks launched together share one row panel of A but sweep across *all* column panels of B: 128 MB of B for each row of blocks, far more than the 24 MB L2 cache. So B comes from DRAM again and again, and at ~245-265 GB/s that's the limit (lesson 02). Grouping 8 row panels together keeps the same few B panels hot in L2. Triton does this with `GROUP_M` (lesson 08), and CUTLASS calls it "swizzling the tile scheduler".

**6. FP8 doubles the speed with the same code.** The kernel works in bytes, so switching to FP8 only changes the `mma` instruction (k16 → k32 per 32 bytes). 132 TFLOPS: 2× our BF16, and 67% of cuBLASLt's FP8. That's lesson 04's precision ladder, now from your own kernel.

## Which tensor cores does GB10 have?

Blackwell comes in two very different flavours. Compile one instruction of each family for four GPUs ([arch_probe.cu](arch_probe.cu)):

| instruction family | sm_121a (GB10) | sm_120a (RTX 50) | sm_100a (B200) | sm_90a (H100) |
|---|---|---|---|---|
| `mma.sync` BF16 (warp-level, Ampere+) | ✅ | ✅ | ✅ | ✅ |
| `mma.sync` FP8 (warp-level, Ada+) | ✅ | ✅ | ✅ | ✅ |
| `wgmma` (warpgroup, Hopper) | ❌ | ❌ | ❌ | ✅ |
| `tcgen05` + TMEM (Blackwell datacenter) | ❌ | ❌ | ✅ | ❌ |

nvcc on sm_121a: `Instruction 'tcgen05.alloc' not supported on .target 'sm_121a'`. Full table: [arch_probe.md](results/arch_probe.md).

- **GB10 (sm_121) has the same tensor-core programming model as the RTX 50 series (sm_120):** warp-level `mma.sync`, with new low-precision types (FP8, FP6, FP4 with block scales, lesson 12). The instruction is synchronous and fed from registers.
- **B200 (sm_100) has `tcgen05`:** an asynchronous MMA issued by one thread, operands read directly from shared memory, the accumulator living in a separate 256 KB **tensor memory (TMEM)**, and pairs of SMs cooperating on one MMA. That's why datacenter Blackwell kernels (FlashAttention-4, CUTLASS `sm_100` examples) don't run on a Spark: the instructions don't exist here.
- **Hopper's `wgmma` (sm_90) is gone on both Blackwells.**
- **Compiler gotcha:** with nvcc 13.4, `-arch=sm_100a` produced PTX for the plain `sm_100` target, and the `tcgen05` probe failed even for B200. `-gencode arch=compute_100a,code=sm_100a` keeps the arch-specific "a" features. This repo uses the explicit `-gencode` form.

## The machine code

`cuobjdump -sass` shows what the PTX became ([sass.md](results/sass.md)):

| kernel | tensor-core instruction | `LDSM` (ldmatrix) | `LDGSTS` (cp.async) |
|---|---|---|---|
| 1 wmma_naive | `HMMA.16816.F32.BF16` | 0 | 0 |
| 2 wmma_smem | `HMMA.16816.F32.BF16` | 0 | 0 |
| 3-5 mma (BF16) | `HMMA.16816.F32.BF16` ×32 per K tile | 12 | 2-4 |
| 6 mma_fp8 | `QMMA.16832.F32.E4M3.E4M3` ×32 per K tile | 12 | 4 |

```
QMMA.16832.F32.E4M3.E4M3 R52, R80, R72, R52 ;     D = A·B + C, all in registers
```

- `HMMA.16816.F32.BF16` is the SASS form of `mma.sync.m16n8k16` BF16. WMMA's 16×16×16 compiles to **two** of them: WMMA is a convenience layer over the same hardware instruction.
- `QMMA.16832.F32.E4M3.E4M3` is the FP8 tensor-core instruction: twice the K per instruction, at the same cost.
- `LDSM.16.M88.4` is `ldmatrix.x4`, and `LDGSTS.E.BYPASS.128` is `cp.async` (load-global-store-shared, 16 bytes, bypassing L1).

## Go deeper

- **The remaining ~30% gap to cuBLAS** comes from: a bigger warp tile (64×64 per warp means fewer `ldmatrix` per `mma`), a swizzled shared-memory layout instead of padding, more registers for a deeper pipeline without losing occupancy, and an epilogue that writes BF16 through shared memory. CUTLASS (lesson 13) packages all of these.
- **Occupancy vs pipeline depth:** a block here uses ~100 registers × 256 threads and 40 KB of shared memory. Two blocks fit on one SM (64K registers, 100 KB of shared memory); registers would not allow a third. A 3-stage pipeline needs 60 KB, so only one block fits, and the SM loses the other block's work to hide latency ([pipeline_sweep.md](results/pipeline_sweep.md)).
- **PTX ISA reference** for `mma.sync`, `ldmatrix`, `cp.async` and the fragment layouts: https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions
- **A good long-form walkthrough** of the same steps on Ampere/Ada: https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html
- **Next:** lesson 12 uses the FP4 block-scaled version of this instruction (`kind::mxf4nvf4`), the one that gives NVFP4 its 324 TFLOPS.
