# 06.08 · Quantization math

**Why on the Spark:** decode speed on GB10 is set by bytes read per token (lesson 02), and the 324 TFLOPS NVFP4 rung only exists for 4-bit data (lesson 04). Quantization is how you get there. This chapter is the maths behind every recipe in Part 7.

## Uniform (affine) quantization

```
q  = clamp( round(x / s) + z,  q_min, q_max )        quantize   (integer code)
x̂ = s · (q − z)                                      dequantize (what the matmul sees)
```

- **s (scale)** is the step size Δ: the real-world value of one integer step.
- **z (zero point)** shifts the grid. *Symmetric*: z = 0 and the grid is ±q_max. It's the cheapest option, and the usual choice for weights. *Asymmetric*: `s = (max − min)/(2^b − 1)`, `z = round(−min/s)`. It suits one-sided data such as post-ReLU activations.
- **absmax scale:** `s = max|x| / q_max` (q_max = 7 for INT4, 127 for INT8). Nothing gets clipped, but a single outlier stretches the grid for everyone else.

→ used in lessons 15 and 17

## The noise model: Δ²/12

If x is spread over many steps, the rounding error is roughly uniform on [−Δ/2, Δ/2]:

```
E[(x − x̂)²] ≈ Δ² / 12
SNR ≈ 6.02 · bits + c  dB        (each extra bit halves Δ: 4× less noise, +6 dB)
```

c depends on how far the max sits from typical values: c ≈ 0 dB for uniform data, about −10 dB for Gaussian data with a per-tensor absmax (the max of 4M samples sits ~5σ out). Measured on the Spark below, Δ²/12 is exact to 2 digits.

The total error splits into two parts:
- **rounding error** (inside the range): `∝ Δ²`, and gets *smaller* as you clip harder
- **clipping error** (outside the range): grows fast as you clip harder

The best clip trades one against the other. For INT4 it's ~0.7·max on Gaussian data and ~0.4·max on heavy-tailed data (measured).

→ used in lessons 17 and 20 (ModelOpt's `mse` calibration and AWQ's clip search do exactly this sweep)

## Granularity: who shares a scale

| Granularity | Scale per… | Overhead (bits/weight) | Note |
|---|---|---|---|
| per-tensor | whole tensor | ~0 | one outlier ruins it |
| per-channel | output row | 16 / K ≈ 0 | standard for INT8 weights |
| per-group g | g values along K | 16 / g (FP16 scale) | g = 128 → 4.125, g = 32 → 4.5 |
| **NVFP4** | 16 values | 8/16 + tiny = **4.5** | E4M3 block scale + FP32 tensor scale |
| **MXFP4** | 32 values | 8/32 = **4.25** | E8M0 (power of two) scale |
| MXFP8 | 32 values | 8.25 | E8M0 scale |

Smaller groups mean each scale fits its local data better, at the cost of more bits spent on scales. The **two-level scale** in NVFP4 (FP32 global × FP8 per block) is needed because an E4M3 block scale only spans 2^−9 … 448. The global scale shifts the whole tensor into that window.

**Bits-per-weight accounting** (what lesson 16 turns into tokens/s):

```
bpw  = element_bits + scale_bits / group_size (+ zero_bits / group_size if asymmetric)
size ≈ params · bpw / 8 bytes                 8B params @ 4.5 bpw ≈ 4.5 GB  (vs 16 GB in BF16)
```

→ used in lessons 15 and 16

## Integer vs float grids

```
INT4 grid:  −7 … 7, evenly spaced               → best for flat (uniform) data
FP4 grid:   ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}       → dense near 0, sparse at the edges
```

Weights and activations are **bell-shaped with tails**: most values sit near zero and a few are large. A log-spaced (float) grid puts its levels where the data is, and keeps a coarse level for the tail. The measurements below confirm this on heavy-tailed data, but also show **INT4 with the same block-16 scaling slightly beats NVFP4 on plain Gaussian data**. With only 16 values per block, the block's own max does most of the work. Real weights have tails, which is one reason NVIDIA chose FP4 elements.

→ used in lessons 15 and 21

## Weights vs activations

| Scheme | Weights | Activations | Notes |
|---|---|---|---|
| W4A16 (weight-only) | 4-bit | BF16 | weights dequantized in the kernel. Helps decode (memory-bound), doesn't help prefill |
| W8A8 (FP8) | FP8 | FP8 | runs on the 182 TFLOPS rung, near-lossless |
| W4A4 (NVFP4) | NVFP4 | NVFP4 | runs on the 324 TFLOPS rung, speeds up prefill too. The hardest one |

**Why activations are harder:**
- they change with every input, so their scales must be computed **at runtime** (dynamic) or **calibrated** from sample data (static)
- LLM activations have **outlier channels**: a few hidden dimensions 10-100× larger than the rest, every token
- you can't fix activation errors offline the way GPTQ fixes weight errors

## Outliers and the remedies

- **Keep it in BF16:** sensitive layers (often `lm_head`, embeddings, the first/last blocks, MoE routers) are skipped. That's the cheapest recipe decision.
- **SmoothQuant:** move the difficulty from activations to weights with a per-channel scale `s`. The product is unchanged:
  ```
  Y = X·W = (X · diag(s)⁻¹) · (diag(s) · W)       s_j = max|X_j|^α / max|W_j|^(1−α),  α ≈ 0.5
  ```
- **Rotations (QuaRot, SpinQuant):** multiply by an orthogonal matrix `R` (often a Hadamard matrix): `Y = (X·R)(Rᵀ·W)`. The rotation spreads one big outlier over all channels, so the data becomes Gaussian-like and easy to quantize (chapter 01).
- **Smaller groups:** the outlier only spoils its own block of 16.

→ used in lessons 20 and 21

## Error compensation: GPTQ (and OBS)

What matters isn't the weight error but the **layer output error** on real inputs X (columns = calibration tokens):

```
minimize  ‖W·X − Ŵ·X‖²  =  Σ_rows  (w − ŵ)ᵀ H (w − ŵ),       H = X·Xᵀ   (the Hessian of this loss)
```

- **Round-to-nearest (RTN)** minimizes `‖w − ŵ‖²` and ignores H.
- **GPTQ** quantizes one input column at a time. When column i gets rounding error `eᵢ`, it **updates the columns not yet quantized** so they cancel that error on the calibration data:
  ```
  δ = (wᵢ − q(wᵢ)) / [H⁻¹]ᵢᵢ
  W[:, i+1:] −= δ · [H⁻¹]ᵢ,ᵢ₊₁:                (using the Cholesky factor of H⁻¹, with dampening λ·mean(diag H))
  ```
  The quantized weights end up *further* from the originals (weight error 0.12 → 0.22 below) but produce *closer outputs*. This is the Optimal Brain Surgeon idea from 1993, made fast.
- **act-order:** quantize the columns with the largest inputs first, while many columns remain to absorb their error.
- **AWQ:** find the ~1% "salient" input channels (large activations), scale those weights up by `s` before quantization (and the activations down by `s`), so they get relatively finer steps. No weight updates, just a search over `s` and the clip ratio on calibration data.

→ used in lessons 18 and 20

## What a "recipe" decides

1. **Format:** NVFP4, MXFP4, FP8, INT4 W4A16, EXL3 …
2. **Granularity:** per-channel, group size, block scale format
3. **Scale algorithm:** absmax, MSE-optimal clipping, AWQ search
4. **Error compensation:** none (RTN) or GPTQ (± act-order)
5. **What to skip:** layers kept in BF16 (lm_head, router, first/last block, attention?)
6. **Activations:** static (calibrated) or dynamic scales. KV cache in FP8?
7. **Calibration set:** what text, how many samples, sequence length. It should match how the model will be used.
8. **Evaluation:** KL vs BF16, perplexity, tasks, speed (lesson 19)

→ the whole of Part 7, especially lesson 20

## Run it

```bash
uv run -q lessons/06-math-toolkit/08_quantization_math.py
```

Full results: [08_quantization_math.md](results/08_quantization_math.md).

**(a) Rounding noise matches Δ²/12:**

| Data | Bits | Δ | Predicted Δ²/12 | Measured MSE | SNR |
|---|---|---|---|---|---|
| uniform U(−1,1) | 8 | 0.0079 | 5.167e-06 | 5.165e-06 | 48.1 dB |
| uniform U(−1,1) | 4 | 0.1429 | 1.701e-03 | 1.701e-03 | 22.9 dB |
| normal N(0,1) | 8 | 0.0419 | 1.460e-04 | 1.459e-04 | 38.4 dB |
| normal N(0,1) | 4 | 0.7594 | 4.806e-02 | 4.805e-02 | 13.2 dB |

**(b) Group size on heavy-tailed weights (INT4, Student-t ν=4, 4096×4096):**

| Granularity | bits/weight | Relative error |
|---|---|---|
| per-tensor | 4.000 | 0.967 |
| per-channel | 4.004 | 0.434 |
| group 128 | 4.125 | 0.193 |
| group 64 | 4.250 | 0.160 |
| group 32 | 4.500 | 0.131 |
| group 16 | 5.000 | 0.106 |

**(c) Best clip ratio (INT4 per-channel):** 0.7 on normal data (MSE × 0.55), 0.4 on heavy-tailed (MSE × 0.33).

**(d) Integer vs float 4-bit grids (relative error):**

| Data | INT4 g16 + FP8 scale (4.5 b) | NVFP4 (4.5 b) | MXFP4 (4.25 b) | INT4 per-channel (4 b) |
|---|---|---|---|---|
| uniform | **0.066** | 0.102 | 0.144 | 0.071 |
| normal | **0.086** | 0.095 | 0.115 | 0.157 |
| heavy-tailed | 0.107 | **0.092** | 0.131 | 0.434 |

**(e) GPTQ-lite vs round-to-nearest (512×512 layer, INT4/INT3 group 128, held-out inputs):**

| Bits | Weight error RTN / GPTQ | Output error RTN | GPTQ | GPTQ act-order | Gain |
|---|---|---|---|---|---|
| 4 | 0.118 / 0.221 | 0.116 | 0.096 | **0.081** | 1.44× |
| 3 | 0.275 / 0.542 | 0.274 | 0.238 | **0.198** | 1.39× |

- **The noise model is exact:** measured/predicted = 1.00 in every row, and 4 extra bits (INT4 → INT8) buy ~25 dB (6.02 dB/bit).
- **Granularity is the biggest lever.** Per-tensor INT4 on heavy-tailed data is useless (97% error). Group 128 cuts that 5× for 0.125 extra bits. After that, each halving of the group cuts the error by only ~18% while its bit cost doubles (+0.125 → +0.25 → +0.5 → +1).
- **Grids matter less than scales, but they do matter.** FP4 wins only on tailed data, and MXFP4's power-of-two scales cost ~20-45% more error than NVFP4's FP8 scales.
- **GPTQ makes the weights worse and the outputs better.** The weight error doubles while the output error drops 1.4×. That's the whole point: measure the error that matters (lesson 19).

## Cheat sheet

| Idea | Formula |
|---|---|
| Quantize / dequantize | `q = clamp(round(x/s) + z)`, `x̂ = s(q − z)` |
| absmax scale | `s = max|x| / q_max`, q_max = 2^(b−1) − 1 |
| Asymmetric | `s = (max − min)/(2^b − 1)`, `z = round(−min/s)` |
| Rounding noise | `MSE ≈ Δ²/12`, `SNR ≈ 6.02·b + c dB` |
| Bits per weight | `b + scale_bits / group` (NVFP4 4.5, MXFP4 4.25) |
| Model size | `params · bpw / 8` bytes |
| SmoothQuant | `X·W = (X·diag(s)⁻¹)(diag(s)·W)` |
| Rotation | `X·W = (X·R)(Rᵀ·W)`, `RᵀR = I` |
| GPTQ objective | `min ‖WX − ŴX‖²`, `H = XXᵀ` |
| GPTQ update | `W[:, j>i] −= (wᵢ − q(wᵢ))/H⁻¹ᵢᵢ · H⁻¹ᵢ,ⱼ` |

## Go deeper

- Gholami et al. (2021), *A Survey of Quantization Methods for Efficient Neural Network Inference*: the standard overview.
- Frantar et al. (2022), *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, and Hassibi & Stork (1993), *Optimal Brain Surgeon*.
- Lin et al. (2023), *AWQ*; Xiao et al. (2022), *SmoothQuant*; Ashkboos et al. (2024), *QuaRot*.
- Dettmers et al. (2022), *LLM.int8()*: where the activation outlier channels were first described.
- NVIDIA's NVFP4 introduction: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
