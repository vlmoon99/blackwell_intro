# 06.05 · Statistics

**Why on the Spark:** every claim in this series is a measurement, such as "324 TFLOPS", "NVFP4 loses 1 point on GSM8K", or "recipe B beats recipe A". Statistics tells you when a difference is real and when it's noise, and which error metric to trust when you judge a quantized tensor.

## Describing a sample

| Statistic | Formula | Notes |
|---|---|---|
| Mean | `x̄ = Σxᵢ / n` | pulled around by outliers |
| Median (p50) | middle value | robust: the default for benchmark timings |
| Percentile pₖ | value below which k% fall | p99 = "tail latency" in serving |
| Std (sample) | `s = √(Σ(xᵢ−x̄)² / (n−1))` | n−1 (Bessel) because x̄ was estimated from the same data |
| IQR | p75 − p25 | robust spread. "Outlier" if outside `[p25 − 1.5·IQR, p75 + 1.5·IQR]` |
| Skewness | `E[z³]`, `z = (x−μ)/σ` | asymmetry. 0 for symmetric data |
| Kurtosis | `E[z⁴]` | **tail weight**: 3 for a normal, much larger for data with outliers |
| Correlation | `ρ = Cov(X,Y)/(σ_X σ_Y)` ∈ [−1, 1] | linear relation only. Cosine similarity is ρ without centering |

**Kurtosis is your outlier detector.** Before choosing a quantization recipe you look at per-layer kurtosis of weights and activations, because high-kurtosis layers are the ones to keep in higher precision, rotate, or clip carefully.

→ used in lesson 20 (layer sensitivity).

## Uncertainty: standard error and confidence intervals

```
standard error of the mean   SE = s / √n
95% confidence interval      x̄ ± 1.96 · SE         (CLT, n not tiny)
```

**For an accuracy (a pass/fail rate p on n questions)** the per-question outcome is Bernoulli, `Var = p(1−p)`:

```
SE = √(p(1−p)/n)          95% CI ≈ p ± 1.96 √(p(1−p)/n)
```

At p = 0.7 and n = 100 that's **±9 points**. So "the quantized model scored 68% vs 72% on 100 GSM8K questions" means *nothing*. Use more questions, or a paired test.

**Bootstrap** (no formula needed): resample your n results with replacement thousands of times, recompute the metric each time, and take the 2.5th and 97.5th percentiles. It works for any metric (median latency, KL, F1).

→ used in lesson 19 (eval harness).

## Comparing two models: pair your data

If both models answer *the same* questions, compare per question:

```
dᵢ = correct_B(i) − correct_A(i)        SE_paired = std(d) / √n
```

The two models agree on most questions, so `std(d)` is small and the paired test is far more sensitive than treating the runs as independent. Do the same for latency: run A and B interleaved on the same inputs, not one after the other (clocks and temperature drift).

→ used in lessons 19, 21 (shootout).

## Benchmark timing

- **Warm up.** The first call pays for kernel selection (cuBLAS heuristics), lazy CUDA init, memory allocation and clock ramp-up.
- **Measure GPU time with CUDA events** (lesson 02), not `time.time()` around asynchronous launches.
- **Report the median, and p99 for tails.** The mean is dragged by one-off stalls.
- **Know the noise sources:** GPU boost clock vs power and temperature (GB10 is power-limited at ~85 W), other processes on the GPU, CPU launch overhead for small kernels, and the memory allocator.
- **Throughput from time:** `TFLOPS = 2·M·N·K / t / 10¹²`.

## Error metrics for quantization

With x the original and x̂ the quantized/dequantized values, e = x̂ − x:

| Metric | Formula | Good for | Misleads when |
|---|---|---|---|
| MSE / RMSE | `mean(e²)`, `√MSE` | overall energy of the error | scale differs between tensors: compare relative |
| Relative RMSE | `‖e‖ / ‖x‖` | comparing across layers | dominated by the largest values |
| SNR (dB) | `10·log₁₀(Σx² / Σe²)` | quick quality number. +6 dB ≈ +1 bit | same as above |
| Cosine similarity | `x·x̂ / (‖x‖‖x̂‖)` | direction kept? (what a matmul cares about) | 0.995 looks great but can hide large rare errors |
| Max abs error | `max \|e\|` | finding outliers that got clipped | tells you nothing about the typical value |
| Median relative error | `median(\|e\|/\|x\|)` | typical per-element damage | explodes for x ≈ 0, so ignore it on its own |

None of these is the final answer. What matters is the **model's output distribution** (KL, chapter 06), because some layers tolerate big errors and others don't.

→ used in lessons 15, 19, 20.

## Run it

```bash
uv run -q lessons/06-math-toolkit/05_statistics.py
```

Results: [results/05_statistics.md](results/05_statistics.md). The timing table is **one run**. Re-run it and the numbers move a little, which is the point of this chapter.

**(a) One 4096³ BF16 matmul, timed 200 times individually with CUDA events, no warmup**

| samples | mean ms | median ms | p1 ms | p99 ms | max ms | std ms | 95% CI of mean | TFLOPS @ median |
|---|---|---|---|---|---|---|---|---|
| all 200 | 2.438 | 1.529 | 1.475 | 1.980 | **176.852** | 12.395 | ±1.718 | 89.9 |
| after dropping first 10 | 1.564 | 1.530 | 1.479 | 1.972 | 1.996 | 0.105 | ±0.015 | 89.8 |

First 5 calls (ms): **176.85**, 1.53, 1.46, 1.50, 1.54

**(b) 95% CI of an eval score, true accuracy 70%**

| questions n | formula ±(points) | bootstrap ±(points) | fresh re-runs: 95% range |
|---|---|---|---|
| 50 | 12.7 | 12.0 | 58.0 – 82.0 |
| 100 | 9.0 | 8.0 | 61.0 – 79.0 |
| 500 | 4.0 | 3.9 | 66.0 – 74.0 |
| 1000 | 2.8 | 2.8 | 67.1 – 72.7 |
| 5000 | 1.3 | 1.3 | 68.7 – 71.3 |

**(b2) Model B fixes 30 of A's mistakes and breaks 10 of A's correct answers (+4 points), 500 questions**

| test | difference | 95% CI | significant? |
|---|---|---|---|
| unpaired | +4.0 | ±5.6 | no |
| paired | +4.0 | ±2.5 | **yes** |

**(c) The same NVFP4 quantizer on three tensors (4096×4096, all std 1)**

| tensor | skew | kurtosis | MSE | rel. RMSE | SNR dB | cosine | max abs err | median rel. err | SNR dB, INT4 per-tensor |
|---|---|---|---|---|---|---|---|---|---|
| normal | 0.0 | 3.0 | 0.0090 | 0.095 | 20.4 | 0.9955 | 0.742 | 0.102 | 13.3 |
| Student-t (ν=3) | −0.8 | 444.6 | 0.0082 | 0.091 | 20.9 | 0.9959 | 4.347 | 0.119 | **0.2** |
| normal + 1% outlier columns ×20 | 0.1 | 195.6 | 0.0082 | 0.091 | 20.9 | 0.9959 | 3.974 | 0.112 | 6.2 |

What the numbers show:
- **One cold call ruins the mean.** The first matmul took 177 ms (cuBLAS setup plus the first launch), 115× the median. It pushes the mean up 56% and the std up over 100×. The median barely notices. Always warm up and report medians.
- **Small evals are coin flips.** With 100 questions the CI is ±9 points, and a fresh run of the *same* model lands anywhere from 61 to 79. You need ~1,000+ questions for ±3 points.
- **Pairing more than halves the error bar** (±5.6 → ±2.5), turning a "no" into a "yes" with the same data.
- **Block scaling hides outliers from the average metrics.** NVFP4's scale per 16 values adapts to each block, so MSE, SNR and cosine are almost identical on all three tensors, and only *max error* shows the outliers (0.74 → 4.3). A per-tensor INT4 scale has to stretch to the largest outlier, and SNR collapses from 13.3 dB to 0.2 dB: the normal values all round to zero. That is the whole case for fine-grained scales (chapter 08). The Student-t kurtosis (444) is unstable, because for ν ≤ 4 the true kurtosis is infinite, so one extreme sample can dominate it.

## Cheat sheet

| Concept | Formula |
|---|---|
| Sample std | `√(Σ(xᵢ−x̄)²/(n−1))` |
| Standard error | `s/√n` |
| 95% CI | `x̄ ± 1.96·SE` |
| Accuracy CI | `p ± 1.96√(p(1−p)/n)`. n=100 → ±9, n=1000 → ±2.8 (p=0.7) |
| Paired SE | `std(dᵢ)/√n` |
| Kurtosis | `E[((x−μ)/σ)⁴]`, normal = 3 |
| Correlation | `Cov(X,Y)/(σ_X σ_Y)` |
| SNR | `10·log₁₀(Σx²/Σe²)` dB, ≈ 6 dB per bit |
| Cosine | `x·x̂ / (‖x‖‖x̂‖)` |
| TFLOPS | `2MNK / t / 1e12` |

## Go deeper

- Efron & Tibshirani, *An Introduction to the Bootstrap*: the classic, very readable.
- Miller (2024), *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations* (arXiv 2411.00640): paired tests and clustered SEs for LLM evals.
- Hoefler & Belli (2015), *Scientific Benchmarking of Parallel Computing Systems*: how to report performance numbers honestly.
- `torch.utils.benchmark.Timer`: PyTorch's own timer, with warmup, medians and IQR built in.
