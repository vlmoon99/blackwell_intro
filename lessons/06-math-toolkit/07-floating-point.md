# 06.07 · Floating point

**Why on the Spark:** every speed-up in lesson 04 came from using fewer bits per number. To know what you give up at each step (range, precision, safe summation), you need to know how a float is built.

## How a float is built

```
value = (−1)^s · 2^(e − bias) · 1.m        (normal numbers)
value = (−1)^s · 2^(1 − bias) · 0.m        (subnormals: e = 0, fill the gap down to zero)
bias  = 2^(E−1) − 1                        E = exponent bits, M = mantissa bits
```

- The **exponent** sets the **range**: how big and how small a number can get.
- The **mantissa** sets the **precision**: how many steps there are between two powers of two. There are always 2^M of them.
- **ULP** (unit in the last place) is the gap to the next number: `ULP(x) ≈ |x| · 2^−M`. So the *relative* precision is constant, `ε = 2^−M`, whatever the size of x. This is the key difference from integers, whose steps are a fixed *absolute* size.
- Decimal digits ≈ `M · log10(2) ≈ 0.3·M`.
- **Special values:** IEEE formats (FP32, FP16, BF16, E5M2) reserve the top exponent for ±inf and NaN. The small ML formats spend those codes on numbers instead. E4M3 has no inf and one NaN pattern per sign, and FP6/FP4 have neither.

→ used in lesson 15 (formats by hand)

## Range vs precision of every format

| Format | Bits | Max | Min normal | ε (ULP at 1.0) | Digits | Typical use |
|---|---|---|---|---|---|---|
| FP32 | 32 | 3.4e38 | 1.2e-38 | 1.2e-7 | 6.9 | master weights, optimizer state, accumulators |
| TF32 | 19 (in 32) | 3.4e38 | 1.2e-38 | 9.8e-4 | 3.0 | FP32 matmuls on tensor cores (inputs rounded only) |
| FP16 | 16 | 65504 | 6.1e-5 | 9.8e-4 | 3.0 | inference activations; training needs loss scaling |
| BF16 | 16 | 3.4e38 | 1.2e-38 | 7.8e-3 | 2.1 | default for training + inference (FP32's range) |
| FP8 E4M3 | 8 | 448 | 0.0156 | 0.125 | 0.9 | weights + activations (more precision) |
| FP8 E5M2 | 8 | 57344 | 6.1e-5 | 0.25 | 0.6 | gradients (more range) |
| FP6 E2M3 | 6 | 7.5 | 1 | 0.125 | 0.9 | MXFP6 |
| FP6 E3M2 | 6 | 28 | 0.25 | 0.25 | 0.6 | MXFP6, more range |
| FP4 E2M1 | 4 | 6 | 1 | 0.5 | 0.3 | NVFP4 / MXFP4 elements, only usable with block scales |
| E8M0 | 8 | 1.7e38 | 5.9e-39 | ×2 steps | 0 | MX block scale: a pure power of two |

The rule of thumb that falls out of this table:
- **Weights and activations** need precision, so they use more mantissa (E4M3).
- **Gradients** span many orders of magnitude, so they use more exponent (E5M2).
- **Scales** only need range (E8M0), or range plus a little precision (E4M3 in NVFP4).

FP4 E2M1 can only hold **±{0, 0.5, 1, 1.5, 2, 3, 4, 6}**, which is 15 distinct values. FP8 E4M3 has 253 finite values (0 … 448). With so few values, low-bit formats only work with **scales** (chapter 08).

→ used in lessons 09, 12, 15, 31

## Rounding

- **Round-to-nearest-even (RNE)** is the default. It's unbiased on average across *different* values, but biased for a value that repeats. Example: `1 + 2^−9` always rounds to `1.0` in BF16 (ULP = 2^−7), so a million copies average to 1.000000.
- **Stochastic rounding (SR)** rounds up with probability equal to the fraction left over: `P(up) = (x − ⌊x⌋)/ULP`. That makes it **unbiased in expectation**: the same million copies average to 1.001958 (exact: 1.001953). Low-precision *training* needs it, because tiny updates `w += lr·g` would otherwise vanish (lesson 31: NVFP4 training uses SR on gradients).
- **Overflow:** a value above the max becomes inf (FP16, E5M2) or is **saturated** to the max. PyTorch's cast to E4M3 saturates (500 → 448). Quantizers clamp explicitly so they never depend on that behaviour.

→ used in lessons 31 and 32

## Accumulation error

When you add K numbers one after another, each addition adds a rounding error of up to ½ ULP of the *running sum*:

```
worst case:     error ≲ K · ε · Σ|xᵢ|
random signs:   error ~ √K · ε · (typical size)       (errors are a random walk)
stall:          once |sum| > 2·|xᵢ| / ε, adding xᵢ does nothing at all
```

- This is why **tensor cores multiply in low precision but accumulate in FP32**. A dot product of length K = 8192 in a BF16 accumulator would be ruined (see the table below: a BF16 running sum stalls at 256).
- **Tree (pairwise) reduction** turns the K into log₂K. GPU reductions do this naturally.
- **Kahan summation** carries the lost low bits in a second variable `c`. Its error is about ε, independent of K.

→ used in lessons 08, 10 and 11 (accumulators in your own kernels)

## Catastrophic cancellation

`a − b` with a ≈ b keeps the *absolute* error of a and b but loses most of the significant digits. Typical places it bites:
- `var = E[x²] − E[x]²`: use Welford or two passes instead
- LayerNorm/RMSNorm in low precision: compute it in FP32
- `log(1 + x)` for small x: use `log1p`

## Softmax: overflow, max-subtraction, online softmax

```
softmax(x)ᵢ = exp(xᵢ) / Σⱼ exp(xⱼ)  =  exp(xᵢ − m) / Σⱼ exp(xⱼ − m)      for any m, take m = max(x)
logsumexp(x) = m + log Σ exp(xⱼ − m)
```

In FP16, `exp(12) > 65504` = inf, so a naive softmax returns NaN. Subtracting the max makes every exponent ≤ 0, so it can't overflow.

**Online softmax** (FlashAttention's core trick) never needs the whole row at once. It walks over chunks and keeps a running max `m` and denominator `l`:

```
m_new = max(m, max(chunk))
l     = l · exp(m − m_new) + Σ exp(chunk − m_new)       (rescale the old sum to the new max)
m     = m_new
```

The output (and the weighted sum of V in attention) is rescaled the same way. This lets attention run tile by tile in on-chip memory.

→ used in lessons 23 and 24

## Loss scaling: FP16 vs BF16

FP16's smallest normal is 6e-5, and many gradients are smaller than that, so they underflow to 0. **Loss scaling** multiplies the loss by S (e.g. 2^16) before backward and divides the gradients by S before the optimizer step. *Dynamic* loss scaling halves S whenever an inf appears.

**BF16 has FP32's exponent** (min normal 1e-38), so nothing underflows and no loss scaling is needed. That alone is why BF16 replaced FP16 for training. The price is less precision (2 decimal digits), which FP32 master weights make up for.

→ used in lessons 28 and 31

## Floating point isn't associative

`(a + b) + c ≠ a + (b + c)`. With a = 1e8, b = −1e8, c = 1, FP32 gives 1 one way and 0 the other. On a GPU, the order of a reduction depends on the kernel, tile size and thread count, so **the same model can give slightly different logits** across batch sizes, kernels or GPUs. Small differences between two runs are normal. Lesson 19 compares models with **KL divergence over many tokens**, not exact equality.

→ used in lesson 19

## Run it

```bash
uv run -q lessons/06-math-toolkit/07_floating_point.py
```

Full results: [07_floating_point.md](results/07_floating_point.md).

| Summing 1M numbers in U(0,1) (1000 lanes × 1000 adds) | Sum | Relative error |
|---|---|---|
| BF16 running sum, BF16 accumulator | 256,000.00 | 4.9e-01 |
| BF16 inputs, FP32 accumulator (tensor-core style) | 499,789.01 | 1.1e-09 |
| FP32 running sum | 499,790.62 | 2.7e-08 |
| FP32 running sum, Kahan compensated | 499,790.64 | 4.1e-10 |
| FP32 `torch.sum` (tree reduction) | 499,790.62 | 2.2e-08 |
| FP64 `torch.sum` (reference) | 499,790.64 | 0 |

| Softmax / ordering test | Result |
|---|---|
| FP16 naive softmax of [10, 12, 15] | [0, NaN, NaN] (exp(12) = inf) |
| FP16 safe softmax | [0.0064, 0.0471, 0.9463], max error 2.1e-04 |
| Online softmax, 32 chunks vs full (FP32) | max \|diff\| 1.5e-08 |
| 10M `randn` summed: default / 1000 chunks / shuffled | 3912.350586 / 3912.350830 / 3912.351074 |
| FP64 reference | 3912.351096 |

- **A BF16 accumulator stalls.** Every lane got stuck at exactly 256: at 256 the BF16 ULP is 2, so adding a number below 1 rounds away. The result is half the true sum. The same BF16 *inputs* summed into FP32 are almost exact. That's the tensor-core design in one line.
- **Kahan beats a plain FP32 sum by ~70×**, and a tree reduction is about as good as a running sum here because each lane is short.
- **The online softmax matches the full softmax** to FP32 rounding (1.5e-8). Doing it in chunks loses nothing.
- **Three summation orders give three answers** in the 7th digit, all correct to FP32 precision. Expect this from every GPU kernel.

## Cheat sheet

| Idea | Formula |
|---|---|
| Value (normal) | `(−1)^s · 2^(e−bias) · 1.m`, `bias = 2^(E−1) − 1` |
| Relative precision | `ε = 2^−M`, `ULP(x) ≈ |x|·ε` |
| Decimal digits | `≈ 0.3 · M` |
| Range | `max ≈ 2^(e_max−bias) · (2 − 2^−M)` |
| Sum error, worst / random | `K·ε·Σ|x|` / `√K·ε` |
| Sum stalls when | `|sum| > 2|x| / ε` |
| Safe softmax | `exp(x − max) / Σ exp(x − max)` |
| Online softmax | `m' = max(m, max c)`, `l' = l·e^(m−m') + Σ e^(c−m')` |
| Stochastic rounding | `P(round up) = frac / ULP` → unbiased |
| Loss scaling | `backward(S·L)`, `g ← g/S`; not needed in BF16 |

## Go deeper

- Goldberg (1991), *What Every Computer Scientist Should Know About Floating-Point Arithmetic*: the classic.
- OCP *Microscaling Formats (MX) v1.0 Specification*: the exact E2M1 / E2M3 / E3M2 / E8M0 definitions.
- Micikevicius et al. (2022), *FP8 Formats for Deep Learning*: why E4M3 for forward and E5M2 for backward.
- Milakov & Gimelshein (2018), *Online normalizer calculation for softmax*, and Dao et al. (2022), *FlashAttention*.
- Higham, *Accuracy and Stability of Numerical Algorithms*, chapter 4, for summation error bounds.
