# 13 · CUTLASS NVFP4 GEMM, and where the missing TFLOPS go

**Goal:** run NVIDIA's own CUTLASS FP4 GEMM on GB10, compare it with cuBLAS and our [lesson 12](../12-fp4-block-scaled-mma/) kernel, measure the chip's real FP4 ceiling, and account for the gap between "1 PFLOP" on the box and what a GEMM actually gets.

```bash
uv run -q lessons/13-cutlass-and-profiling/run.py            # first run: clones CUTLASS + compiles (~3 min)
sudo lessons/13-cutlass-and-profiling/profile.sh             # optional: Nsight Compute (needs admin, see below)
```

CUTLASS is pinned to **v4.8.0** (commit `098de2a652cf`) and cloned into `build/` (git-ignored). We build its GeForce-Blackwell example **79a** (`79a_blackwell_geforce_nvfp4_bf16_gemm.cu`) straight with `nvcc` for `sm_121a`; no CMake needed. `run.py` patches a copy of it in `build/patched/` in three small ways: a `--swizzle` option, the slow CPU correctness check only for small sizes, and an MXFP4 copy (one type: `nv_float4_t` → `mx_float4_t`).

## Results

**0. The speed of light** ([peak.md](results/peak.md)). `peak.cu` issues FP4 MMAs back to back from registers, with no memory traffic at all:

| Instruction | TFLOPS | Watts | SM clock | FLOPs per SM per clock |
|---|---|---|---|---|
| NVFP4 (`OMMA.SF ... UE4M3.4X`) | **473.5** | 50.1 | 2411 MHz | **4,091 ≈ 4,096** |
| MXFP4 (`OMMA.SF ... E8`) | 473.4 | 50.1 | 2411 MHz | 4,091 |

**1. CUTLASS's own correctness check** ([cutlass_check.md](results/cutlass_check.md)): NVFP4 and MXFP4 both *Passed* against its CPU reference at 1024³.

**2. One scheduler setting** ([swizzle.md](results/swizzle.md)), CUTLASS NVFP4 at 8192³:

| swizzle | 0 (example default) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| TFLOPS | 94.1 | 92.8 | 156.6 | 271.3 | **356.8** | 360.9 |

**3. Everyone side by side** ([speed.md](results/speed.md)), CUTLASS with swizzle 8:

| Size | Kernel | TFLOPS | Watts | SM clock | % of measured peak | % of peak *at its own clock* | % of 500 (spec) |
|---|---|---|---|---|---|---|---|
| 4096³ | cuBLAS NVFP4 | 322.3 | 88.6 | 2184 | 68 | 75 | 64 |
| 4096³ | ours (lesson 12 v3) | 178.9 | 90.4 | 2370 | 38 | 39 | 36 |
| 4096³ | CUTLASS NVFP4 | 300.0 | | | 63 | | 60 |
| 4096³ | CUTLASS MXFP4 | 302.0 | | | 64 | | 60 |
| 8192³ | cuBLAS NVFP4 | 332.4 | 85.6 | 2138 | 70 | **79** | 66 |
| 8192³ | ours (lesson 12 v3) | 192.8 | 91.8 | 2307 | 41 | 43 | 39 |
| 8192³ | CUTLASS NVFP4 | **353.1** | | | 75 | | 71 |
| 8192³ | CUTLASS MXFP4 | **362.7** | | | 77 | | 73 |

CUTLASS rows have no watts or clock because the example binary spends seconds on CPU-side setup, which would water the samples down.

**4. Nsight Systems: what actually ran** ([nsys_kernels.md](results/nsys_kernels.md)), at 4096³:

| Launched by | Kernel name | avg µs | TFLOPS |
|---|---|---|---|
| our code | `gemm_fp4_kernel<16, 3, 3>` | 723.7 | 189.9 |
| `torch._scaled_mm` | `cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1_ue4m3xe2m1_f32_bf16_bf16_128x128x256_1x1x1_0_tnn_align32_o_vs16_bias_bf16_relu` | 392.8 | 349.9 |
| CUTLASS example | `cutlass::device_kernel<cutlass::gemm::kernel::GemmUniversal<...>>` | 431.8 | 318.3 |

## What you're seeing

**1. cuBLAS *is* CUTLASS.** The kernel PyTorch launched for NVFP4 is named `cutlass3x_sm120_...`: a CUTLASS 3.x kernel compiled into cuBLAS. Its name is its config:
- `s16864`: built on the same m16n8k64 instruction we called in lesson 12
- `ue4m3xe2m1`: NVFP4 for both operands
- `128x128x256`: tile size
- `1x1x1`: cluster shape
- `tnn`: layouts (A K-major, the "TN" of lesson 04)
- `vs16`: scale vector size 16

So "library vs CUTLASS" isn't two technologies; it's the same templates with different tuning. With the right swizzle, the open-source example even beats cuBLAS at 8192³ (353 vs 332).

**2. The real ceiling is 4,096 FP4 FLOPs per SM per clock.** That's 2,048 FP4 multiply-adds per SM each cycle, or 1/4 of one `m16n8k64` instruction per SM per clock. Times 48 SMs times 2.41 GHz gives **473 TFLOPS**. NVIDIA's "1 PFLOP" is with 2:4 sparsity; half of it is the 500 dense we've been using. That implies 500 / (4096 × 48) = **2.54 GHz**, a clock this unit never sustained during our runs (it held 2.41 GHz).

**3. Moving data costs more power than the maths.** The pure-MMA kernel runs at full clock on just **50 W**. A real GEMM doing the same instruction pulls **86–92 W**, because now the data also streams from DRAM through L2 and shared memory into registers. That hits GB10's power limit, so the clock drops: cuBLAS runs at ~2140 MHz. That alone lowers its ceiling from 473 to **~420 TFLOPS**.

**4. Where "1 PFLOP" goes, for cuBLAS at 8192³:**

```
1000  marketing: FP4 with 2:4 sparsity
 500  dense (÷2)                                                   spec
 473  measured ceiling at 2.41 GHz (the spec implies ~2.54 GHz)   peak.cu
 420  ceiling at the 2.14 GHz cuBLAS really runs at (power limit)  peak × clock ratio
 332  measured cuBLAS: 79% of its own ceiling                      the last ~21% = kernel overheads
```

The last 21% is what a profiler is for: warps waiting on loads, `__syncthreads`/barrier stalls, the epilogue, and the last partial "wave" of tiles. At 4096³ that's 1,024 tiles of 128×128 on 48 SMs = 21.3 waves, so the 22nd wave runs a third full.

**5. The same L2 lesson twice.** CUTLASS at swizzle 0 does **94** TFLOPS at 8192³, and swizzle 8 gives **357**: 3.8× from one integer. It's exactly what our v3 kernel found in lesson 12. Two FP4 operands of 32 MB each don't fit the 24 MiB L2, so the *order* in which tiles are launched decides how often the same B tile is fetched from DRAM. cuBLAS picks a good order by itself. The example's default doesn't.

**6. Our kernel's 43% at its own clock** is the gap from lesson 12's list: smaller K tile (128 vs 256), no warp specialisation, `__syncthreads` per tile, a plain epilogue. Interestingly, ours runs at a *higher* clock (2307 vs 2138 MHz) on the same ~90 W. Wasted cycles still burn power, so being slow doesn't make it cool.

## Nsight Compute: why each kernel is where it is

`ncu` replays one kernel launch many times while reading the hardware counters. On this machine counters are admin-only (`RmProfilingAdminOnly: 1`), so it needs `sudo`:

```bash
sudo lessons/13-cutlass-and-profiling/profile.sh
grep -E 'Compute \(SM\) Throughput|Memory Throughput|DRAM Throughput|Achieved Occupancy|Registers Per Thread|Duration' lessons/13-cutlass-and-profiling/results/ncu_*.txt
```

It profiles one 4096³ launch each of cuBLAS NVFP4, our kernel and CUTLASS. You get `build/ncu_*.ncu-rep` (open them in the Nsight Compute GUI, e.g. on your laptop) and text summaries in `results/ncu_*.txt`.

**Measured** (one 4096³ launch each, from two `sudo` runs of profile.sh; full text in [cuBLAS](results/ncu_cublas_nvfp4.txt), [ours](results/ncu_ours_nvfp4.txt), [CUTLASS](results/ncu_cutlass_nvfp4.txt)):

| Metric (section) | cuBLAS NVFP4 | ours (v3) | CUTLASS 79a |
|---|---|---|---|
| Kernel | `cutlass3x_sm120_bstensorop_..._128x128x256` | `gemm_fp4_kernel<16,3,3>` | `GemmUniversal<... MainloopSm120TmaWarpSpecializedBlockScaled ...>` |
| Duration (SpeedOfLight) | 487 µs | 909 µs | 523 µs |
| → TFLOPS under ncu (2·4096³ ÷ duration) | 282 | 151 | 263 |
| Compute (SM) Throughput % | 61.8 | 32.4 | 56.8 |
| Tensor pipe cycles active % (ComputeWorkloadAnalysis) | **61.8** | **32.4** | **56.8** |
| Memory Throughput % (here: L2) | 60.0 | 74.5 | 55.5 |
| DRAM Throughput % | not exposed on GB10 | not exposed | not exposed |
| L2 Hit Rate % | 89.9 | 95.5 | 91.5 |
| Achieved / theoretical occupancy % | 20.8 / 25 | 16.2 / 16.7 | 20.9 / 25 |
| Registers per thread · block size | 168 · 384 | 126 · 256 | 168 · 384 |
| Shared memory per block | 88 KB | 68 KB | 88 KB |
| Warp cycles per issued instruction | 16.4 | 21.3 | 18.0 |
| Top warp stalls (WarpStateStats, sampled) | sleeping 50.8k, math-pipe throttle 23.8k, wait 23.6k, long scoreboard 3.9k | MIO throttle 50.9k, LG throttle 29.8k, math-pipe throttle 29.4k, wait 27.5k, barrier 21.7k | sleeping 48.3k, math-pipe throttle 27.7k, wait 19.6k |

`ncu` locks the clocks, so the TFLOPS row is lower than section 3's stopwatch. The ratios between kernels are what to compare.

What the table shows:
- **The counters agree with the stopwatch, for all three.** Tensor pipe busy %, divided into 473 TFLOPS: cuBLAS 61.8% ≈ 292, CUTLASS 56.8% ≈ 269, ours 32.4% ≈ 153. Each is within a few % of the TFLOPS from the measured duration. "Tensor pipe active %" really is "% of the FP4 ceiling".
- **cuBLAS and CUTLASS are the same kernel family.** Same tile (128×128×256), 384 threads, 168 registers, 88 KB of shared memory, same stall profile. cuBLAS's pick is about 7% faster at this size, and at 8192³ CUTLASS wins (section 3): the differences are in tile scheduling, not in the mainloop.
- **cuBLAS and CUTLASS: compute-side, not memory-bound.** About 90% of loads hit L2, and warps barely wait on memory (long scoreboard is small). *Sleeping* is the top stall by design: producer warps load tiles with TMA, then sleep on an `mbarrier` until the consumer warps free a buffer. The second stall, *math pipe throttle*, is the one you want: warps waiting because the tensor core is busy.
- **Ours is limited by issuing loads, not by DRAM.** Our top two stalls are *MIO throttle* (the queue for shared-memory instructions, here our `ldmatrix` fragment loads, is full) and *LG throttle* (the queue for global-memory instructions, here our 16-byte `cp.async` copies, is full). In our kernel every thread issues its own share of the tile copies, so load instructions crowd out MMAs in the issue slots. CUTLASS replaces all those `cp.async`s with one TMA bulk copy per tile, issued by one producer warp. That is the main reason it does about 1.75× the work per cycle.
- **Our `__syncthreads` costs show up as *barrier* (21.7k samples).** CUTLASS has none: its warps sync through `mbarrier`s per pipeline stage, so consumers start as soon as their own tile lands.
- **Higher "Memory Throughput %" is not better here.** Ours shows 74.5% (vs 55-60%) at *lower* speed: the L2 is busy serving many small requests, not more useful bytes. Same work, more traffic per FLOP.
- **Occupancy is low on purpose in all three.** One block per SM (16.7-25% theoretical). Big tiles and few warps, as the "How to read it" list below says. More occupancy would not fix ours; fewer load instructions would.

**How to read it:**
- **Speed of Light** compares how busy the SMs are vs the memory system, as % of peak. A good FP4 GEMM is high on Compute and moderate on Memory. If Memory is the high one, tiles are being re-fetched (think swizzle, bigger tiles).
- **Compute Workload Analysis** has a pipe-utilisation chart. Find the tensor pipe: that row *is* "% of the 473 TFLOPS ceiling" from the counters' point of view.
- **Warp State Stats** says what warps wait on, per instruction issued:
  - *Long Scoreboard*: waiting for global/L2 memory.
  - *Barrier*: waiting at `__syncthreads`, which our kernel has once per K tile.
  - *Short Scoreboard*: shared-memory loads.
  - *Math Pipe Throttle*: the tensor core is busy, which is the stall you *want*.
- **Occupancy** matters less than you'd think for GEMMs. CUTLASS runs few warps with big tiles on purpose. What counts is that the tensor pipe stays fed.
- **Roofline chart**: the same plot as lesson 02, but for one kernel. A GEMM should sit at the compute roof, far to the right of the ridge.

Nsight Systems (step 4) needs no admin rights. Open the timelines with `nsys-ui lessons/13-cutlass-and-profiling/build/timeline_*.nsys-rep` to see every kernel, the NVTX ranges ("cuBLAS NVFP4", "ours ...") and the gaps between launches.

## Go deeper

- **What CUTLASS's sm120 kernel does differently:** a *warp-specialised* mainloop, where producer warps issue TMA bulk copies into a multi-stage shared-memory ring and consumer warps run the MMAs, synchronised by hardware `mbarrier`s instead of `__syncthreads`. See `include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp`, and the builder that picks it: `include/cutlass/gemm/collective/builders/sm120_blockscaled_mma_builder.inl`.
- **Example 79b** writes the *output* in NVFP4 too (with freshly computed scales): the shape a fused "quantize the next layer's input" epilogue takes in a real inference engine (Part 8). **79c** mixes MXFP8 × MXFP6. **79d** is a grouped GEMM: many small GEMMs in one launch, the building block of MoE layers.
- **Sparsity:** example 80 (`80_blackwell_geforce_sparse_gemm`) runs the 2:4 sparse path, which is where the "1 PFLOP" comes from, as long as your weights really are 2:4 sparse.
- **CUTLASS Python / CuTe DSL:** CUTLASS 4 can also write these kernels in Python (`python/CuTeDSL`), the same layouts without C++ templates.
- **Nsight Compute docs:** https://docs.nvidia.com/nsight-compute/ProfilingGuide/ (metrics, stall reasons, roofline).
