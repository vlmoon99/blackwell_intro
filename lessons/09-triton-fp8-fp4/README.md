# 09 · FP8 and block-scaled FP4 in Triton

**Goal:** write the low-precision matmuls from lesson 04 ourselves, in Triton. Then check which tensor-core instruction each one really uses on GB10, and how close we get to cuBLAS.

```bash
uv run -q lessons/09-triton-fp8-fp4/fp8_fp4_triton.py      # ~1 min (autotuning compiles ~20 tile configs per format)
```

![triton fp8 fp4](results/triton_fp8_fp4.png)

| Format | Bits per value | Our Triton kernel | torch / cuBLAS | Error vs exact | Tensor-core instruction (from the PTX) |
|---|---|---|---|---|---|
| BF16 | 16 | 96.3 | 97.2 | 0.29% | `mma.sync m16n8k16 bf16` |
| FP8 E4M3, scale per tensor | 8 | 186.7 | 197.5 | 3.75% | `mma.sync m16n8k32 e4m3` |
| FP8 E4M3, scale per row / column | 8 | **188.0** | 55.5 | 3.74% | `mma.sync m16n8k32 e4m3` |
| MXFP8 | 8 + 8/32 | 135.0 | 169.7 | 4.15% | `m16n8k32 kind::mxf8f6f4.block_scale.scale_vec::1X ... ue8m0` |
| **MXFP4** | 4 + 8/32 | **225.7** | *refused* | 16.2% | `m16n8k64 kind::mxf4nvf4.block_scale.scale_vec::2X ... ue8m0` |
| NVFP4, without hints | 4 + 8/16 | 169.7 | – | 13.4% | same as below |
| **NVFP4** | 4 + 8/16 | **233.2** | 322.6 | 13.4% | `m16n8k64 kind::mxf4nvf4.block_scale.scale_vec::4X ... ue4m3` |

TFLOPS for an 8192³ matmul. Results: [triton_fp8_fp4.md](results/triton_fp8_fp4.md). The instruction evidence for every kernel is in [ptx_evidence.md](results/ptx_evidence.md). The errors match lesson 04 exactly, because the inputs are the same and quantized the same way, so the kernels compute the same thing.

## What you're seeing

**1. Triton runs MXFP4 natively on GB10, where PyTorch refuses it.** Lesson 04 hit *"MXFP4 scaling only supported for B200/B300"*. Triton 3.8 compiles `tl.dot_scaled(..., "e2m1", ...)` straight to the hardware's block-scaled instruction:

```
mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0
```

Nothing is emulated: there is no conversion to BF16 and no ordinary `mma` in the loop. The tensor core reads 4-bit values plus their scales and multiplies them directly. The same goes for MXFP8 (`kind::mxf8f6f4`) and NVFP4 (`kind::mxf4nvf4 ... ue4m3`). This is GB10's `sm_121a` target: a warp-level `mma.sync` with block scaling added. The datacenter B200 (`sm_100a`) has `tcgen05.mma` and tensor memory instead (lesson 01).

**2. FP8 is easy; we get within ~5% of cuBLAS.** An FP8 matmul is just `tl.dot` on `float8e4nv` tiles with an FP32 accumulator (→ 06.07), plus one multiply by the scales at the end (the *epilogue*). Scale per row and per column costs nothing extra: it's a vector multiply on the output tile. Our kernel runs 3.4× faster than torch's per-row path, because PyTorch sends per-row scales to a generic CUTLASS kernel built for `sm_100`, which isn't tuned for GB10. Per-row/per-channel FP8 is the common choice for real models (→ 06.08), and in Triton it's free.

**3. The block-scaled kernels were slow at first, because of how they loaded the scales.** The first NVFP4 version did 170 TFLOPS. The PTX showed why: the 4-bit data arrived through the async pipeline (`cp.async`, loaded several stages ahead), but the scales came one byte at a time with blocking loads (`ld.global.b8`) at every K step. The tensor cores waited for memory latency on every iteration.

The fix is two lines that tell the compiler each row's scales are contiguous and aligned:

```python
rs = tl.max_contiguous(tl.multiple_of(rs, BK // G), BK // G)
KS = tl.multiple_of(KS, 16)
```

Now the scales join the pipeline too (`async_copy_global_to_local ... f8E4M3FN` in the TTGIR), and NVFP4 jumps to 233 TFLOPS (+37%) with **bit-identical** output.

MXFP8 needed one more step. With `BK = 128` a row has only 4 scale bytes, and the pipeliner skipped them. Autotune picks `BK = 256` with smaller tiles, which gives 8 bytes per row, and that took it from ~46 to ~135 TFLOPS.

> Lesson: when a Triton kernel is slow, read what it compiled to. `kernel[grid](...)` returns a handle; `handle.asm["ttgir"]` and `handle.asm["ptx"]` show you every load and every `mma`.

**4. We reach 72% of cuBLAS on NVFP4, not 100%.** The profiler shows cuBLAS calls `cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1_..._128x128x256`. That's the same `m16n8k64` instruction, but hand-tuned CUTLASS: TMA loads, warp specialization (some warps only load, others only compute), and an exact shared-memory layout with no bank conflicts. Our kernel is ~40 lines of Python. Lesson 13 builds the CUTLASS version and profiles the difference.

**5. MXFP4 has more error than NVFP4 (16.2% vs 13.4%) for 0.25 bit less.** That's lesson 04's point again: scales per 32 values that can only be powers of two (E8M0) fit the data worse than FP8 scales per 16 (→ 06.08).

## How the scales are laid out

Triton and cuBLAS want the *same numbers* in different *places*:

```
Triton (this lesson)                    cuBLAS (lesson 04, common/formats.py: to_blocked)
--------------------                    -------------------------------------------------
A scales: [M, K/G]  plain row-major     A scales: swizzled into 128 x 4 tiles, interleaved 32 x 16
B scales: [N, K/G]  plain row-major     so one load gives a warp exactly the scales its MMAs need
          (NOT transposed, even
           though B is used as [K, N])
G = 32 for MX (E8M0 as uint8),
G = 16 for NVFP4 (E4M3)
```

With a plain layout, the kernel has to shuffle the scales into the registers each MMA reads. In the TTGIR this shows up as a `local_load` from shared memory into a `#linear` layout, every K step. cuBLAS skips that work because the swizzle was done once, when the weights were quantized. Production Triton kernels (e.g. Triton's own block-scaled matmul tutorial for B200) also take a pre-shuffled scale layout for the same reason.

The data itself: FP4 is packed 2 per byte, with the **first value in the low nibble**. That's the same as `pack_fp4` in `common/formats.py`, so the bytes from lesson 04 feed straight in (`.view(torch.uint8)`). Both A and B are K-major: B is stored `[N, K]` and read as a `[K, N]` tile.

## Go deeper

- **Why the block sizes are 16 and 32.** One `mma.sync` for 4-bit types has K = 64. `scale_vec::4X` gives each row 4 scales for those 64 values (one per 16, NVFP4); `scale_vec::2X` gives 2 (one per 32, MXFP4). For 8-bit types K = 32, so `scale_vec::1X` means one scale (MXFP8). The block size is a property of the **instruction**: each scale arrives packed in one 32-bit register next to the data. That's why NVFP4 can't use blocks of 8 and MXFP4 can't use blocks of 64 on the tensor cores.
- **FP6 and mixed pairs.** The hardware's `kind::mxf8f6f4` also accepts 6-bit operands (`e3m2`, `e2m3`) and mixed pairs such as FP8 × FP4. Triton 3.8's `dot_scaled` takes `e2m1`, `e4m3`, `e5m2`, `bf16` and `fp16`, so mixed FP8 × FP4 works (e.g. FP8 activations × FP4 weights), but FP6 doesn't. FP6 is rare anyway: it saves only 25% over FP8 and packs awkwardly (4 values per 3 bytes).
- **NVFP4's global scale** is applied in the epilogue (`acc * global_scale`), once per output, exactly like the FP8 per-tensor scale. It costs nothing.
- **Where this is used in practice:** vLLM and SGLang write their **MoE** kernels in Triton (`fused_moe`). Each expert is a small matmul, and Triton makes it easy to fuse the routing gather, the FP8/FP4 dequantization or `dot_scaled`, and the activation into one kernel.
- **Debugging tools:** `TRITON_PRINT_AUTOTUNING=1` prints the winning config. `MLIR_ENABLE_DUMP=1` dumps every compiler stage. `handle.asm` holds `ttir`, `ttgir`, `llir`, `ptx` and `cubin`. Lesson 13 adds Nsight Compute.
- **The instruction itself** is documented in the PTX ISA under *"Warp-level matrix multiply-accumulate with block scaling"* (`mma.sync ... .block_scale`). Lesson 12 calls it by hand from CUDA C++.
