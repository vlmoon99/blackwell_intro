# 06.04 · Probability

**Why on the Spark:** an LLM *is* a probability distribution over the next token, weight init and attention scaling are variance arguments, and stochastic rounding is how low-precision training stays unbiased. Sampling settings change what you get out of the model you just quantized.

## Random variables and distributions

A **random variable** X maps outcomes to numbers.

| | Discrete | Continuous |
|---|---|---|
| Describes it | PMF `p(x) = P(X = x)`, `Σ p(x) = 1` | PDF `f(x)`, `∫ f(x) dx = 1`, `P(a<X<b) = ∫ₐᵇ f` |
| Cumulative | CDF `F(x) = P(X ≤ x)` (both) | |

The ones you'll meet:

| Distribution | Formula / shape | Where it shows up |
|---|---|---|
| Uniform U(a, b) | flat, mean (a+b)/2, var (b−a)²/12 | rounding error of a quantizer (step Δ → error var Δ²/12), stochastic rounding noise |
| Normal N(μ, σ²) | `f = exp(−(x−μ)²/2σ²) / (σ√2π)` | weight init, most weights of a trained layer, sums of many things (CLT) |
| Categorical | `P(X = i) = pᵢ`, one draw from V options | the next token |
| Laplace | `f ∝ exp(−\|x−μ\|/b)`, sharper peak, fatter tails | trained weights often look more Laplace than normal |
| Student-t (ν) | `f ∝ (1 + x²/ν)^−(ν+1)/2`; ν→∞ gives normal | heavy tails, i.e. **outliers** in activations. Those outliers are what break naive quantization |

→ used in lessons 15, 20 (choosing scales for heavy-tailed data).

## Expectation and variance

```
E[X]      = Σ x p(x)           (or ∫ x f(x) dx)
Var[X]    = E[(X − E X)²] = E[X²] − (E X)²       std = √Var
E[aX + bY] = a E[X] + b E[Y]                     (always: linearity)
Var[aX]   = a² Var[X]
Var[X + Y] = Var X + Var Y + 2 Cov(X, Y)          (= Var X + Var Y if independent)
Independent ⇒ E[XY] = E[X] E[Y],  Cov = 0       (the converse is false)
```

**The one result you'll use constantly:** a dot product of K independent terms with variance 1 has variance K, so its **std grows like √K**:

```
Var[a·b] = Σᵢ Var[aᵢ bᵢ] = K       →  std(a·b) = √K
```

Consequences:
- **Init:** `y = W x` with fan-in n. To keep `Var[y] ≈ Var[x]`, draw `W ~ N(0, 1/n)` (Xavier/LeCun). ReLU zeros half the signal, so use `2/n` (Kaiming/He).
- **Attention:** `q·k` over head dim d has std √d. Dividing by √d keeps softmax inputs O(1), so it doesn't saturate into a one-hot.
- **Low-precision accumulation:** independent rounding errors also add like √K. That's why a 4096-long FP32 accumulation of BF16 products is fine, and why accumulating *in* BF16 isn't (chapter 07).

→ used in lessons 24 (attention scaling), 28 (init when training from scratch).

## Law of large numbers and the CLT

- **LLN:** the sample mean `x̄ₙ → E[X]` as n grows.
- **CLT:** `x̄ₙ ≈ N(μ, σ²/n)` for large n, whatever X's distribution (if its variance is finite). Hence the **standard error σ/√n**, so 4× more samples halves the noise (chapter 05).
- Student-t with ν ≤ 2 has infinite variance, and its sample means converge badly. Real activation outliers are milder but still make "average error" misleading.

## Conditional probability, Bayes, and the chain rule

```
P(A | B) = P(A, B) / P(B)
Bayes:  P(A | B) = P(B | A) P(A) / P(B)
Chain rule:  P(x₁, …, x_T) = Π_t P(x_t | x₁, …, x_{t−1})
```

**An autoregressive LLM is the chain rule.** It outputs `p(x_t | x_<t)` for every position. Generating text means sampling from it one token at a time. Training maximizes `Σ_t log p(x_t | x_<t)`, i.e. minimizes cross-entropy (chapter 06).

→ used in lesson 23 (the decode loop).

## Softmax and sampling

```
pᵢ = softmax(z / T)ᵢ = exp(zᵢ/T) / Σⱼ exp(zⱼ/T)       z = logits, T = temperature
```

| Method | Rule | Effect |
|---|---|---|
| Greedy | `argmax pᵢ` | deterministic. T → 0 is the same thing |
| Temperature T | divide logits by T | T < 1 sharpens (less entropy), T > 1 flattens |
| Top-k | keep the k largest, renormalize | caps the candidate count |
| Top-p (nucleus) | keep the smallest set with `Σ p ≥ p_top`, renormalize | candidate count adapts: 1 when the model is sure, hundreds when it isn't |
| Min-p | keep `pᵢ ≥ min_p · p_max` | like top-p, scaled by the top token's confidence |

Quantization noise flattens or shifts these distributions slightly. At T = 0 it only matters when it flips the argmax. At higher T it matters everywhere, and that's why we score quantized models on full distributions (KL, chapter 06), not on one sampled answer.

**Speculative decoding in one line:** a cheap draft model proposes token x with probability q(x). The big model accepts it with probability `min(1, p(x)/q(x))`, and on rejection it samples from `normalize(max(0, p − q))`. The output is then **exactly** distributed as p, so speed is free and quality is unchanged.

→ used in lessons 23 (sampler), 27 (speculative decoding).

## Stochastic rounding

Round x up with probability equal to its fractional distance to the lower grid point:

```
SR(x) = ⌊x⌋_grid + Δ  with prob (x − ⌊x⌋_grid)/Δ,   else ⌊x⌋_grid
E[SR(x)] = x            (unbiased)            Var = O(Δ²)
```

Round-to-nearest (RTN) is deterministic and **biased** when updates are smaller than half a grid step: they round away to nothing every time. SR keeps them *on average*. That's how FP8/BF16/FP4 training can update weights whose gradients are tiny compared to the weights.

→ used in lessons 31 (low-precision training), 32 (QAT).

## Run it

```bash
uv run -q lessons/06-math-toolkit/04_probability.py
```

Results: [results/04_probability.md](results/04_probability.md).

**(a1) Dot product of K standard-normal pairs**

| K | std(a·b) | √K | std(a·b / √K) |
|---|---|---|---|
| 16 | 4.01 | 4 | 1.003 |
| 256 | 16.01 | 16 | 1.000 |
| 4096 | 64.15 | 64 | 1.002 |
| 16384 | 127.89 | 128 | 0.999 |

**(a2) Activation std through 50 random Linear+ReLU layers (width 1024)**

| init | layer 1 | layer 10 | layer 25 | layer 50 |
|---|---|---|---|---|
| std = 1 (naive) | 18.7 | 3.05e+13 | inf | nan |
| std = 1/√n (Xavier/LeCun) | 0.584 | 0.0271 | 0.000137 | 2.57e-08 |
| std = √(2/n) (Kaiming, for ReLU) | 0.826 | 0.866 | 0.792 | 0.862 |

**(b) Softmax over a 32,000-token vocab, mean over 512 positions**

| temperature | entropy (bits) | 2^H (effective choices) | p(top-1) | tokens kept by top-p 0.9 | top-p 0.95 |
|---|---|---|---|---|---|
| 0 (greedy) | 0 | 1 | 1.000 | 1 | 1 |
| 0.3 | 0.37 | 1.3 | 0.901 | 1 | 2 |
| 0.7 | 0.94 | 1.9 | 0.760 | 2 | 2 |
| 1.0 | 2.35 | 5.1 | 0.631 | 187 | 728 |
| 1.5 | 10.14 | 1128.8 | 0.219 | 11615 | 16717 |
| 2.0 | 13.65 | 12883.5 | 0.041 | 18972 | 23281 |

**(c) Start at 1.0, add 0.001 ten thousand times (exact answer 11.0), 4096 runs**

| accumulator | mean result | std over runs |
|---|---|---|
| FP32 (reference) | 11.0008 | 0 |
| BF16, round-to-nearest | **1.0** | 0 |
| BF16, stochastic rounding | 10.9918 | 0.5811 |

What the numbers show:
- **√K is exact:** dividing by √K gives std 1.00 at every K. That's the `1/√d` in attention and the `1/√n` in init.
- **Init is a variance problem:** std = 1 blows up to inf by layer 25, and Xavier slowly dies with ReLU (each layer loses half the variance). Kaiming stays flat for 50 layers. Normalization layers (RMSNorm) are the modern safety net.
- **Temperature isn't linear:** going from T = 1 to 1.5 jumps from ~5 effective choices to over 1,000, because the long tail of 32k tokens suddenly gets mass. Top-p 0.9 at T = 1 keeps 187 tokens on average: most positions keep a handful, but uncertain positions keep thousands.
- **RTN can freeze a value completely:** BF16 has 8 mantissa bits, so near 1.0 the step is 2⁻⁷ ≈ 0.0078. Adding 0.001 rounds back to 1.0 every time. SR lands on 10.99 ± 0.58, unbiased but noisy. FP32 master weights (chapter 09) are the other fix.

## Cheat sheet

| Concept | Formula |
|---|---|
| Linearity | `E[aX+bY] = aE[X] + bE[Y]` |
| Variance | `Var X = E[X²] − (E X)²`, `Var[aX] = a² Var X` |
| Sum of independents | `Var[ΣXᵢ] = ΣVar Xᵢ` → std of a K-term dot ∝ √K |
| Init | Xavier `Var W = 1/n` (or `2/(n_in+n_out)`), Kaiming `2/n` |
| Attention | `softmax(QKᵀ/√d)` |
| Standard error | `σ/√n` |
| Uniform rounding error | step Δ → var `Δ²/12` |
| Bayes | `P(A\|B) = P(B\|A)P(A)/P(B)` |
| Chain rule | `P(x₁..x_T) = Π P(x_t \| x_<t)` |
| Softmax with T | `exp(zᵢ/T) / Σ exp(zⱼ/T)` |
| Spec-decoding accept | `min(1, p(x)/q(x))` |
| Stochastic rounding | `E[SR(x)] = x` |

## Go deeper

- Glorot & Bengio (2010), *Understanding the difficulty of training deep feedforward neural networks*, and He et al. (2015), *Delving Deep into Rectifiers*: the init papers.
- Holtzman et al. (2019), *The Curious Case of Neural Text Degeneration*: why top-p exists.
- Leviathan et al. (2023), *Fast Inference from Transformers via Speculative Decoding*: the acceptance rule and the proof that it's exact.
- Gupta et al. (2015), *Deep Learning with Limited Numerical Precision*: stochastic rounding for training.
- Blitzstein & Hwang, *Introduction to Probability* (free at probabilitybook.net): the best single refresher.
