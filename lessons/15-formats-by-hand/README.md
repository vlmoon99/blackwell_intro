# 15 · Number formats by hand

**Goal:** build every quantization format of this series, bit by bit, in plain PyTorch: INT8, FP8 (E4M3 and E5M2), MXFP4 and NVFP4. Prove they are right by matching PyTorch's casts and the FP4 tensor cores bit for bit, then apply them to **real Qwen3-8B weights**.

```bash
hf download Qwen/Qwen3-8B                          # once, ~16 GB (Hugging Face cache)
uv run -q lessons/15-formats-by-hand/formats_by_hand.py
```

The script reads the weights straight from the `.safetensors` files with no extra library. A safetensors file is just an 8-byte header length, a JSON header (name → dtype, shape, byte offsets) and the raw bytes.

## 1. One routine for every float format

Every small float is the same recipe with different numbers (→ 06.07):

```
format  exponent bits  mantissa bits  bias  largest value
E4M3          4              3          7        448      FP8 for weights and activations
E5M2          5              2         15     57,344      FP8 for gradients (range over precision)
E2M1          2              1          1          6      FP4: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}
```

`round_to_float` does it in four lines: find the exponent `e = floor(log2|x|)` (exactly, with `torch.frexp`), get the gap between neighbours `2^(e − mantissa_bits)`, round to the nearest multiple (ties to even) and saturate at the largest value. Values below the smallest normal number share its exponent; those are the subnormals. `encode_float` then writes the sign, exponent and mantissa fields into an integer.

| Check | Values | Identical |
|---|---|---|
| FP8 E4M3: our bit patterns vs PyTorch `.to(float8_e4m3fn)` | 1,048,576 | 100.0000% |
| FP8 E5M2: our bit patterns vs PyTorch `.to(float8_e5m2)` | 1,048,576 | 100.0000% |
| NVFP4 block scales vs `common/formats.py` | 65,536 | 100.0000% |
| NVFP4 packed bytes vs `common/formats.py` | 524,288 | 100.0000% |

The first version matched only 99.9996% of E4M3 values. The 4 misses were tiny negative numbers that round to zero: they must become **−0** (byte `0x80`), and a plain `x < 0` test says −0 is not negative. `torch.signbit` fixed it. Bit-exact means every corner case counts.

## 2. Our bytes on the tensor cores

The real test is the hardware. We packed real weights (`L18.q_proj`) and random activations with our own code, handed the raw bytes and scales to the FP4 tensor cores (`torch._scaled_mm`, lesson 04), and compared with our own dequantize-then-matmul in FP32:

| Check | Result |
|---|---|
| Tensor cores vs our dequantize + matmul | 4.5 × 10⁻⁷ relative difference (FP32 rounding) |
| Tensor cores vs the exact FP32 product | 13.45% error (both inputs in FP4) |

The tensor cores compute exactly what our 30 lines describe. There's no hidden trick in the format, only speed.

## 3. One real block, byte by byte

Row 0 of layer 18's `q_proj`, values 0-15 ([real_block.md](results/real_block.md)):

```
BF16 values   : +0.0155 -0.0211 +0.0007 -0.0187 -0.0134 +0.0079 -0.0047 -0.0134 -0.0182 +0.0098 +0.0271 +0.0060 -0.0079 +0.0109 -0.0020 -0.0067
block max     : 0.02710
global scale  : 1.5549e-04  (FP32, one per tensor)
block scale   : 30.0000  (stored as FP8 E4M3 byte 0x5f)
FP4 values    : +3.0 -4.0 +0.0 -4.0 -3.0 +1.5 -1.0 -3.0 -4.0 +2.0 +6.0 +1.5 -1.5 +2.0 -0.5 -1.5
4-bit codes   : 5 e 0 e d 3 a d e 4 7 3 b 4 9 b
packed bytes  : e5 e0 3d da 4e 37 4b b9   (8 bytes + 1 scale byte = 16 values)
dequantized   : +0.0140 -0.0187 +0.0000 -0.0187 -0.0140 +0.0070 -0.0047 -0.0140 -0.0187 +0.0093 +0.0280 +0.0070 -0.0070 +0.0093 -0.0023 -0.0070
```

Follow one value: `-0.0211 / (30 × 1.5549e-4) = -4.52` → nearest FP4 is −4 → code `e` (sign bit 8 + code 6). Two codes share a byte, low nibble first: values 0 and 1 (`5`, `e`) become byte `e5`. Sixteen weights cost 9 bytes: 4.5 bits each.

Notice the block's largest value 0.0271 came back as **0.0280**. The ideal scale was 0.0271 / 6 / g = 29.05, but E4M3 can't store 29.05: its neighbours are 28 and 30, and round-to-nearest picked 30. Every value in the block is stretched a little. Choosing scales better than "round the ideal one" is one of the knobs of a quantization recipe (lesson 20).

## 4. What real weights look like

![FP4 grid](results/fp4_grid.png)

| Tensor | Shape | max / std | Kurtosis | Input channels with max > 5× median |
|---|---|---|---|---|
| L0.q_proj | 4096×4096 | 21.2 | 3.9 | 0 |
| L0.down_proj | 4096×12288 | 32.4 | 4.3 | 32 |
| L18.q_proj | 4096×4096 | 16.5 | 4.7 | 0 |
| L18.down_proj | 4096×12288 | **45.9** | 4.2 | 23 |
| Gaussian, same shape and std | 4096×4096 | 5.4 | 3.0 | 0 |

Real weights are close to bell-shaped in the middle (kurtosis ~4, a Gaussian is 3), but their **largest values are 3-8× further out** than a Gaussian's, and `down_proj` has a few dozen input channels with outsized weights (→ 06.05). The right chart shows `down_proj` divided by its NVFP4 block scales: the values fill the FP4 range (red lines), with spikes at ±6 where each block's largest value lands. A few values sit just past ±6 and get clipped: that is the scale-rounding effect from section 3, when the stored scale rounds down.

## 5. Every format on real weights

Relative error of the weights (W·x with random x gives the same numbers). Full table: [format_errors.md](results/format_errors.md).

| Format (bits per value) | L0.q_proj | L18.down_proj | Gaussian | SNR (dB, L18.down_proj) |
|---|---|---|---|---|
| INT8 per-tensor (8) | 4.81% | **10.43%** | 1.23% | 19.6 |
| INT8 per-channel (8) | 0.91% | 1.23% | 0.87% | 38.2 |
| FP8 E4M3 per-tensor (8) | 2.65% | 2.65% | 2.65% | 31.5 |
| FP8 E5M2 per-tensor (8) | 5.27% | 5.28% | 5.27% | 25.6 |
| MXFP4 (4.25) | 11.60% | 11.86% | 11.80% | 18.5 |
| NVFP4 (4.5) | 9.50% | 9.45% | 9.51% | 20.5 |

### What you're seeing

1. **Float formats don't care about the shape of the data.** FP8 E4M3 gives 2.65% on every tensor, real or random. A float's error is *relative* to each value (about 2^−4 for 3 mantissa bits, → 06.07), so outliers don't hurt the small values. NVFP4 and MXFP4 are equally stable, because their small blocks re-scale every 16 or 32 values.
2. **Integers do care.** INT8 with one scale for the whole tensor goes from 1.2% on Gaussian data to **10.4%** on `L18.down_proj`: one huge weight sets the step size for millions of small ones (→ 06.08). One scale per output row (per-channel) brings it back to 1.2%, the best 8-bit result here. That's why INT8 recipes always use per-channel scales.
3. **E4M3 beats E5M2 for weights** (2.65% vs 5.27%). One more mantissa bit halves the error; weights never need E5M2's huge range.
4. **NVFP4 beats MXFP4** (9.5% vs 11.8%) for 0.25 bit more per value: blocks of 16 instead of 32, and an FP8 scale instead of a power of two (→ 06.08, lesson 04).
5. **4-bit weights carry ~10% error per weight**, yet 4-bit models work. Errors in different weights are independent and partly cancel in each dot product, and what matters is the model's *output distribution*, which lesson 19 measures with KL divergence.

## Go deeper

- **Why the global FP32 scale exists:** E4M3 block scales only span 2⁻⁹ to 448. The per-tensor FP32 scale moves the whole tensor into that window. MXFP4 doesn't need one, because E8M0 scales span 2⁻¹²⁷ to 2¹²⁷.
- **Packing order matters:** element `2i` goes in the low nibble, `2i+1` in the high nibble. Get it backwards and the tensor cores silently compute garbage.
- **Swizzled scales:** the scale bytes also need the 128×4 tile layout the hardware reads (`to_blocked`, lesson 04). Lessons 09 and 12 show other layouts for Triton and raw PTX.
- **Specs:** OCP Microscaling (MX) specification v1.0, and NVIDIA's NVFP4 blog: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
