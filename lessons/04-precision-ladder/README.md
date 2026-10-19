# 04 · The precision ladder: fewer bits, more TFLOPS

**Goal:** run *the same* 8192³ matmul in seven number formats on the tensor cores, and measure speed, power and accuracy for each.

```bash
uv run -q lessons/04-precision-ladder/precision_ladder.py
```

![ladder](results/ladder.png)

| Format | Bits per value | TFLOPS | Watts | TFLOPS/W | Error vs exact | × FP32 |
|---|---|---|---|---|---|---|
| FP32 | 32 | 18.2 | 93 | 0.2 | 0.000% | 1.0 |
| TF32 | 19 (stored as 32) | 38.6 | 88 | 0.4 | 0.029% | 2.1 |
| FP16 | 16 | 89.1 | 89 | 1.0 | 0.036% | 4.9 |
| BF16 | 16 | 90.3 | 89 | 1.0 | 0.287% | 5.0 |
| FP8 E4M3 | 8 | 182.2 | 90 | 2.0 | 3.7% | 10.0 |
| MXFP8 | 8 + scale per 32 | 164.9 | 90 | 1.8 | 4.2% | 9.1 |
| MXFP4 | 4 + scale per 32 | *PyTorch refuses on GB10* | | | | |
| **NVFP4** | **4 + scale per 16** | **323.6** | **90** | **3.6** | 13.4% | **17.8** |

Results: [ladder.md](results/ladder.md). The error is measured against an exact FP64 result on random data, which is the worst case. Real model weights behave better, and Part 7 measures that properly.

## What you're seeing

**1. Every halving of bits roughly doubles the speed.** BF16 → FP8 → FP4 goes 90 → 182 → 324 TFLOPS. A tensor core is a fixed area of silicon. Smaller numbers mean simpler multipliers, so more of them fit and each instruction does more maths. Blackwell's new trick is that the 4-bit rung exists at all, with the block scales applied **inside the tensor core**.

**2. Power stays the same (~90 W), so work per watt goes up 18×.** The chip is power-limited: the clock holds at ~2.3 GHz whatever format runs. NVFP4 does 18× more useful work for the same electricity bill. That's the economic argument in lesson 14.

**3. Fewer bits cost accuracy.**
- FP16 and BF16 lose almost nothing.
- FP8 loses a few percent.
- NVFP4 loses noticeably more. With only 4 bits, a number can only be one of 16 values: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}.

  That's why NVFP4 needs **scales**: every 16 numbers share one FP8 "multiplier", so each block is stretched to fit that tiny grid. How you choose those scales, and which layers you keep in higher precision, is exactly what a "**quantization recipe**" is (Part 7).

**4. Software isn't always there yet.**
- **MXFP4** (the open standard: blocks of 32, power-of-two scales) works on GB10's tensor cores in hardware. But this PyTorch build says *"MXFP4 scaling only supported in CUDA for B200/B300"*. In lesson 12 we call the hardware instruction directly from CUDA and run it anyway.
- **TF32** runs at about 2× FP32 on GB10 (39 vs 18 TFLOPS), but still less than half of BF16 (90). This number moves more between runs than the others: an earlier run got only 21 TFLOPS (1.3×). It doesn't matter much here, because BF16 is better in every way for AI.

## How NVFP4 is stored

One 16-value block of a weight row:

```
 values (FP32):   0.12 -0.03  0.51  0.07 ...  (16 numbers)
 block max = 0.51  ->  block scale = 0.51 / 6 = 0.085, stored as FP8 E4M3
 divide by scale:  1.41 -0.35  6.0   0.82 ...
 round to FP4:     1.5  -0.5   6.0   1.0  ...  (4 bits each: 1 sign, 2 exponent, 1 mantissa)
 + one FP32 "global scale" per tensor, so the block scales fit FP8's range
```

Storage per value: 4 bits + 8/16 bits of scale = **4.5 bits**, against 16 for BF16, so models are **~3.5× smaller**. Our hand-written version is in [`common/formats.py`](../../common/formats.py) (`nvfp4_quantize`). Its output gives the same result as the tensor cores, which shows the format holds no hidden tricks.

**NVFP4 vs MXFP4:** NVFP4 uses smaller blocks (16 vs 32) and finer scales (FP8 vs power-of-two only). It costs 0.25 bit more per value and loses less accuracy.

## Go deeper

- **`torch._scaled_mm(a, b.T, scale_a, scale_b)`** is PyTorch's door to the low-precision tensor cores, through cuBLASLt. For block formats the scales must be "swizzled" into 128×4 tiles, the layout the hardware reads (see `to_blocked`).
- **Why B is passed as `b.T`:** the FP8 and FP4 tensor cores want both operands "K-major" (the reduction dimension contiguous in memory). This is the "TN" layout.
- **Why MXFP8 is slower than plain FP8:** it's the same tensor-core rate plus scale handling, and the sm_121 kernels in cuBLAS are less tuned. Its benefit is accuracy on data with outliers, not speed.
- **The 1 PFLOP marketing number:** NVIDIA quotes GB10 at "1 PFLOP FP4" **with 2:4 sparsity** (half the weights forced to zero). Dense, that implies ~500 TFLOPS. We measured ~324, about 65%. The missing part is the power and clock limit plus kernel maturity, and lesson 13 profiles where it goes.
- **NVIDIA's NVFP4 introduction:** https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
