# 12 · The FP4 block-scaled MMA instruction, by hand

**Goal:** call GB10's 4-bit tensor-core instruction directly from CUDA, prove we understand exactly where every value and every scale goes, build a GEMM on it, and run **MXFP4**, the format PyTorch refused in [lesson 04](../04-precision-ladder/).

```bash
uv run -q lessons/12-fp4-block-scaled-mma/run.py     # compiles fp4_mma.cu into build/ on first run
```

The instruction:

```
mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
```

Read it left to right: a **warp-wide** (`sync.aligned`) matrix multiply-add of a **16×64** A tile by a **64×8** B tile into a 16×8 FP32 tile. Inputs are **E2M1** (FP4), and every row of 64 carries **4 scales** (`4X`, one per 16 values) in **UE4M3** (unsigned FP8). That is NVFP4. Swap to `scale_vec::2X ... .ue8m0` and it becomes MXFP4: 2 power-of-two scales per row, one per 32 values.

## Results

**1. One instruction, one warp** ([single_mma.md](results/single_mma.md)): hardware vs a float64 reference computed from the dequantized values.

| Format | Instruction | max \|hardware − reference\| |
|---|---|---|
| NVFP4 | `m16n8k64 kind::mxf4nvf4 scale_vec::4X` | **0 (exact)** |
| MXFP4 | `m16n8k64 kind::mxf4nvf4 scale_vec::2X` | **0 (exact)** |

**2. A tiled GEMM built on it** ([gemm_check.md](results/gemm_check.md)): every version and pipeline depth matches the FP32 reference to 0.166%, which is just the final rounding to BF16.

**3. Speed vs cuBLAS** ([speed.md](results/speed.md)):

| Kernel | 4096³ TFLOPS | 8192³ TFLOPS |
|---|---|---|
| cuBLAS NVFP4 (`torch._scaled_mm`) | 326.9 | 356.3 |
| ours v1: plain 32-bit shared-memory loads | 181.5 | 82.5 |
| ours v2: + `ldmatrix` | 192.7 | 105.7 |
| ours v3: + block swizzle | 184.7 | **201.5** |
| ours v3, **MXFP4** | 193.5 | **213.0** |
| cuBLAS MXFP4 | *refused: "Invalid scaling configuration."* | *refused* |

**4. Power** ([power.md](results/power.md)), at 8192³: cuBLAS 333.6 TFLOPS at 89.7 W, ours 194.7 TFLOPS at 92.2 W.

**5. What the GPU actually runs** (`cuobjdump -sass`, [sass.md](results/sass.md)):

```
OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X R76, R40, R32, R76, R110, R104, URZ ;   <- NVFP4
OMMA.SF.16864.F32.E2M1.E2M1.E8       R80, R56, R64, R80, R68, R61,  URZ ;   <- MXFP4
```

`OMMA` = the 4-bit MMA, `.SF` = with scale factors, `16864` = m16 n8 k64. The last two registers before `URZ` are the scale registers. One machine instruction does 16·8·64 = 8,192 multiply-adds **and** applies 2 × 4 block scales.

## What you're seeing

**1. The register layout is the whole trick.** A warp's 32 lanes split as `lane = 4·g + t` (g = 0..7, t = 0..3), and each lane holds fixed pieces:

```
A (16×64 FP4, 4 registers = 32 values)     B (64×8 FP4, 2 registers = 16 values)
  a0: row g,   k = 8t .. 8t+7                b0: column g, k = 8t .. 8t+7
  a1: row g+8, k = 8t .. 8t+7                b1: column g, k = 32+8t .. 32+8t+7
  a2: row g,   k = 32+8t .. 32+8t+7
  a3: row g+8, k = 32+8t .. 32+8t+7         C/D (16×8 FP32, 4 registers)
                                              d0,d1: row g,   columns 2t, 2t+1
scales (one 32-bit register each)             d2,d3: row g+8, columns 2t, 2t+1
  A: t=0 lanes hold row g, t=1 lanes row g+8 (one byte per 16-value block; t=2,3 unused)
  B: t=0 lanes hold column g
```

Each register is 8 FP4 values = 4 bytes that sit **next to each other in a K-major row**. So if A and B are stored row-major along K (the "TN" layout from lesson 04), every register is a single aligned 32-bit load. The exact 0 error in table 1 proves this map is right, nibble order included (element 2i is the low nibble).

**2. MXFP4 runs fine on GB10.** PyTorch's cuBLAS path refuses it (the message changed since lesson 04, but it's still a no). The hardware doesn't care: same instruction, `scale_vec::2X` and UE8M0 scales, and it's as fast as NVFP4. The gap was always software, not silicon. ([06.08](../06-math-toolkit/08-quantization-math.md) explains why NVFP4 is usually the more accurate choice anyway.)

**3. Getting from one instruction to a GEMM** follows lessons 10–11. Each 128×128 output block streams 128-wide K tiles of A, B and both scale arrays into shared memory with `cp.async`, 2–4 stages deep, so loading tile k+1 overlaps the maths on tile k. 8 warps each compute 64×32 = 4×4 instructions per 64-wide K step. Shared-memory rows are padded to 80 bytes, which makes the fragment loads bank-conflict-free (06.01's layout maths).

**4. What each step bought:**
- **`ldmatrix`** (v2): one instruction loads a full A fragment (4 registers) that took four 32-bit loads before. It was meant for 16-bit 8×8 matrices, but 4-bit data in the same bytes lands in exactly the right lanes. It gives +6% at 4096³.
- **Block swizzle** (v3): about 2× at 8192³ and nothing at 4096³. At 4096³, A and B in FP4 are 8 MB each, and both fit in the 24 MiB L2 cache. At 8192³ they are 32 MB each, so they don't. Launching blocks in plain row order then re-reads B from DRAM for every row of blocks. Grouping 8 block rows together keeps the B tiles they share in L2. Lesson 13 shows CUTLASS has the same switch, with the same effect.

**5. We reach ~57% of cuBLAS (201 vs 356 TFLOPS).** The kernel is correct and simple. What it lacks is engineering, not maths:
- **Bigger K tiles.** cuBLAS's kernel is `...128x128x256...` (lesson 13): half as many synchronisations per FLOP.
- **Warp specialisation.** In CUTLASS, some warps only load (with TMA, the bulk-copy engine) and others only compute, synchronised through hardware barriers. Ours does both in every warp, with a `__syncthreads()` per tile.
- **Register double-buffering.** Load the next fragments while the current MMAs run, instead of load, then compute.
- **The epilogue.** Ours writes BF16 straight from registers. Library kernels stage through shared memory for wide, coalesced stores.

[Lesson 13](../13-cutlass-and-profiling/) measures the real ceiling and profiles exactly where the rest goes.

## Build gotcha: `sm_121a`, not `sm_121`

Block-scaled MMA is an **architecture-specific** feature (the `a` suffix), so a binary that uses it runs only on this chip family.

```bash
nvcc -arch=sm_121a ...                                      # FAILS: also emits generic sm_121 PTX,
                                                            # and ptxas says "not supported on .target 'sm_121'"
nvcc -gencode arch=compute_121a,code=sm_121a ...            # works (also compute_121f / sm_121f, or 120a for RTX 50)
```

## Go deeper

- **Why not `tcgen05`?** Datacenter Blackwell (`sm_100`, B200) has a different tensor-core interface: `tcgen05.mma` issued by **one thread** for a whole CTA (or a pair of them), accumulators in dedicated **tensor memory** (TMEM), operands straight from shared memory. GB10 (`sm_121`) and the RTX 50 series (`sm_120`) don't have it. They keep the Hopper/Ampere-style warp-level `mma.sync`, extended with FP4/FP6/FP8 kinds and block scales. That's why "Blackwell" FP4 kernels written for B200 don't run here (lesson 01's `sm_100` vs `sm_121`).
- **The selectors `{%11,%12}`** after each scale register are *byte-id* and *thread-id*. They let a kernel keep scales for several K steps in one register, or in other lanes, and pick the right ones per instruction. We pass 0 and 0, the default layout above.
- **The other kinds** on the same unit: `kind::mxf8f6f4` (MXFP8 / FP6 / FP4 mixed, k32, 1 scale per 32) and `kind::f8f6f4` (no block scales). Same pattern, different K.
- **Sources:** the PTX ISA, "Warp-level matrix multiply-accumulate with block scaling" (https://docs.nvidia.com/cuda/parallel-thread-execution/), and CUTLASS's `include/cute/arch/mma_sm120.hpp` + `include/cute/atom/mma_traits_sm120.hpp`, which encode the same register layouts as CuTe `Layout`s.
