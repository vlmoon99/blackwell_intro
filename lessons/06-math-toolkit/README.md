# 06 · Math toolkit: everything the rest of the series needs, in one place

**Goal:** refresh all the maths behind quantization, inference, training and multi-GPU work, once, before going deeper. You've studied this before, so it is dense: formulas, intuition, and a script per chapter that shows each idea *happening on the GPU* with measured numbers.

Skim it in one sitting, then come back to a chapter when a later lesson points to it ("→ 06.08").

```bash
# run every chapter (each takes well under a minute)
for f in lessons/06-math-toolkit/[0-9]*_*.py; do uv run -q "$f"; done
```

## Chapters

| # | Chapter | What you need it for | Shows on the GPU |
|---|---|---|---|
| 01 | [Linear algebra](01-linear-algebra.md) | Every layer is a matmul; LoRA = low rank; rotations fix outliers | SVD low-rank error, Hadamard rotation vs NVFP4 error, attention as einsum |
| 02 | [Calculus](02-calculus.md) | Backprop, Hessians (GPTQ), straight-through estimator (QAT) | Hand backprop = autograd; ½·δᵀHδ predicts quantization loss |
| 03 | [Differential equations](03-differential-equations.md) | Gradient descent as an ODE, LR stability, diffusion sampling | Divergence above lr = 2/λmax; Euler vs Heun step counts |
| 04 | [Probability](04-probability.md) | Init scaling, sampling (temperature, top-p), stochastic rounding | Variance of dot products vs K; entropy vs temperature |
| 05 | [Statistics](05-statistics.md) | Trusting benchmarks and evals; error metrics | Timing noise of one matmul; eval confidence intervals; kurtosis |
| 06 | [Information theory](06-information-theory.md) | Cross-entropy loss, perplexity, **KL vs BF16** (our main quant score) | KL / top-1 agreement vs noise; entropy of FP4 codes |
| 07 | [Floating point](07-floating-point.md) | What FP32…FP4 really can represent; accumulation; safe softmax | Format table; summing 1M numbers in 5 ways; online softmax |
| 08 | [Quantization maths](08-quantization-math.md) | Scales, group size, clipping, INT vs FP grids, GPTQ | Δ²/12 check; group-size sweep; GPTQ-lite beats round-to-nearest |
| 09 | [Optimization and training](09-optimization-and-training.md) | SGD/Adam, mixed precision, **memory per parameter**, LoRA/QLoRA, 6·N·D | Optimizer race; memory calculator; real AdamW step memory + MFU |
| 10 | [Performance napkin maths](10-performance-napkin-math.md) | Params from config, tokens/s bounds, KV cache, MoE, batching, **two Sparks** | Measured GEMV bandwidth vs the bound; batch sweep to compute-bound |

## The one-page sheet

The formulas that come up again and again in this series. Each links to the chapter that explains it.

**Shapes and cost (01, 10)**
```
matmul [M×K]·[K×N]            FLOPs = 2·M·N·K          bytes ≈ (M·K + K·N + M·N) · bytes_per_value
arithmetic intensity          AI = FLOPs / bytes       compute-bound if AI > peak_FLOPs / BW  (GB10: ~300-400 for BF16)
forward pass per token        ≈ 2·N_params FLOPs       training ≈ 6·N_params·tokens
decode speed bound            tokens/s ≤ BW / (weight_bytes + KV_bytes)      (only active params for MoE)
KV cache                      2 · layers · kv_heads · head_dim · bytes · context · batch
LoRA                          W' = W + (α/r)·B·A,  trainable = r·(d_in + d_out) per matrix
```

**Learning (02, 03, 09)**
```
chain rule                    ∂L/∂x = (∂L/∂y)·(∂y/∂x)       linear layer: ∂L/∂W = δ·xᵀ,  ∂L/∂x = Wᵀ·δ
softmax + cross-entropy       ∂L/∂logits = p − onehot(y)
SGD                           θ ← θ − η·g        stable on a quadratic only if η < 2/λmax
AdamW                         m = β1·m + (1−β1)·g,  v = β2·v + (1−β2)·g²,  θ ← θ − η·(m̂/(√v̂+ε) + λ·θ)
2nd-order loss change         ΔL ≈ gᵀδ + ½·δᵀHδ    (at a minimum g ≈ 0, so quantization loss ≈ ½·δᵀHδ; GPTQ uses H = 2XᵀX)
memory, full fine-tune        ~16 bytes/param (BF16 weights+grads, FP32 master + Adam m, v) + activations
```

**Probability and information (04, 05, 06)**
```
Var(Σ xᵢwᵢ) = K·Var(x)·Var(w)  → init std ∝ 1/√fan_in, attention divides by √d
softmax with temperature      pᵢ = exp(zᵢ/T) / Σ exp(zⱼ/T)
standard error                σ/√n        eval accuracy 95% CI ≈ ±1.96·√(p(1−p)/n)
entropy                       H(p) = −Σ p log p
cross-entropy (the LM loss)   H(p,q) = −Σ p log q          perplexity = exp(mean CE in nats)
KL divergence                 KL(p‖q) = Σ p log(p/q) = H(p,q) − H(p) ≥ 0
```

**Numbers and quantization (07, 08)**
```
float value                   (−1)^s · 2^(e − bias) · 1.m       relative precision ≈ 2^−mantissa_bits
uniform quantization          q = clamp(round(x/s) + z),  x̂ = s·(q − z),   absmax scale s = max|x| / q_max
rounding noise                MSE ≈ Δ²/12        SNR ≈ 6.02·bits + const dB
NVFP4                         E2M1 values ±{0, .5, 1, 1.5, 2, 3, 4, 6} · FP8 scale per 16 · FP32 per tensor = 4.5 bits/value
safe softmax                  softmax(z) = softmax(z − max z)    (online: carry running max m and sum l)
```

**Two Sparks (10)**
```
tensor parallel, n nodes      each reads 1/n of the weights → bandwidth adds up; cost: 2 all-reduces per layer per token
ring all-reduce               t ≈ 2·(n−1)/n · bytes / link_BW + steps · latency
data-parallel training        all-reduce ~2·N bytes of gradients per step (BF16)
```

## How to read it

- Each chapter opens with **Why on the Spark**, then the core ideas, with a pointer to the lesson that uses each one.
- `## Run it` shows the measured output. Results are saved in [results/](results/).
- `## Cheat sheet` at the end of each chapter is the compressed version. If you only have five minutes, read the cheat sheets.
