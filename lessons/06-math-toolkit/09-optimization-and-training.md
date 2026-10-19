# 06.09 · Optimization and training

**Why on the Spark:** fine-tuning and training are the compute-bound jobs where all 90 BF16 TFLOPS matter. But the 128 GB of memory decides *what* you can train at all. This chapter covers the update rules, plus the arithmetic of memory and FLOPs that tells you before you start whether a job fits and how long it takes.

```bash
uv run -q lessons/06-math-toolkit/09_optimization_training.py
```

## Loss functions

```
MSE (regression):        L = 1/n · Σ (ŷᵢ − yᵢ)²
Cross-entropy (LLMs):    L = −1/n · Σ log p_θ(yᵢ | context)      (p from softmax over the vocab)
Perplexity:              PPL = exp(L)                              (chapter 06)
```

Training minimises the **empirical risk**: the average loss over the dataset. One full pass is too expensive, so each step uses a **minibatch** of B examples. Its gradient is an unbiased but noisy estimate of the full gradient:

```
g_B = 1/B · Σ_{i∈batch} ∇ℓᵢ      E[g_B] = g      std(g_B) ∝ σ / √B
```

Quadrupling the batch halves the noise and costs 4× the compute. That's why "double the batch, ×√2 or ×2 the learning rate" is a rule of thumb. Above a *critical batch size*, more batch stops helping.

→ used in lessons 28 and 30

## SGD and momentum

```
SGD:        θ ← θ − η · g
Momentum:   v ← β·v + g ;   θ ← θ − η · v           (β ≈ 0.9: an average over the last ~1/(1−β) = 10 steps)
```

- **Stability limit** (from chapter 03): on a quadratic with largest curvature λ_max, plain GD diverges if `η > 2/λ_max`.
- **Condition number** `κ = λ_max/λ_min`. The flat directions move at `η·λ_min ≤ 2/κ` per step, so plain SGD needs **~κ steps**.
- **Momentum** cuts that to ~√κ. It builds speed along the consistent (flat) directions and cancels out zig-zags in the steep ones.

→ used in lesson 28

## Adam / AdamW

Each parameter gets its own step size from running averages of the gradient and the squared gradient:

```
m ← β₁·m + (1−β₁)·g                 1st moment (mean),      β₁ = 0.9
v ← β₂·v + (1−β₂)·g²                2nd moment (uncentred), β₂ = 0.95–0.999
m̂ = m / (1−β₁ᵗ)    v̂ = v / (1−β₂ᵗ)   bias correction (m, v start at 0)
θ ← θ − η · ( m̂ / (√v̂ + ε)  +  λ·θ )   AdamW: weight decay λθ added *outside* the adaptive scaling
```

- `m̂/√v̂` is roughly ±1 per parameter, so **η is close to the step size in parameter units**, whatever the gradient scale. That's why Adam's learning rates (1e-4 … 3e-4 for LLMs) carry over between models and SGD's don't.
- Dividing by √v̂ is a cheap **diagonal preconditioner**: it undoes bad scaling per coordinate. In this chapter's test the bad conditioning *is* per-coordinate, so Adam wins easily (see Run it).
- **Decoupled weight decay** (AdamW): in plain Adam, an L2 penalty would get divided by √v̂ as well, so heavily-updated weights would barely decay.
- **ε** (1e-8) prevents division by zero. In low precision it matters: ε must be representable relative to √v̂.

→ used in lessons 28-31

## Learning-rate schedules, warmup, clipping

```
warmup:  η_t = η_max · t / T_warm                         (first ~1-5% of steps)
cosine:  η_t = η_min + ½(η_max − η_min)(1 + cos(π·t/T))
WSD:     warmup → long Stable plateau → short Decay to ~0  (can branch decays from any checkpoint)
clip:    if ‖g‖ > c:  g ← g · c/‖g‖                        (c ≈ 1.0; caps one bad batch)
```

**Why warmup:** at step 0 Adam's v̂ is estimated from very few samples, and the early loss landscape is the sharpest (λ_max is large). A full-size step there breaks chapter 03's `η < 2/λ_max` limit and the loss spikes. Warmup gives the curvature time to settle.

→ used in lessons 28 and 30

## Mixed precision

| Tensor | Precision | Why |
|---|---|---|
| Forward / backward matmuls | BF16 (or FP8, lesson 31) | Tensor-core speed (90 vs 18 TFLOPS) |
| Master weights | FP32 | `θ + η·Δ` with η·Δ ≈ 1e-6·θ would round away in BF16 (8 mantissa bits ≈ 0.4% steps, chapter 07) |
| Adam m, v | FP32 (or 8-bit, blockwise) | v holds g², which spans a huge range |
| Loss, softmax, norms | FP32 | Sums of many terms (chapter 07) |

BF16 has FP32's exponent range, so **no loss scaling** is needed. FP16 training does need it.

→ used in lessons 28 and 31

## Memory accounting

Bytes per parameter for **full fine-tuning** with mixed-precision AdamW:

```
BF16 weights 2 + BF16 grads 2 + FP32 master 4 + Adam m 4 + Adam v 4  =  16 B/param
   (PyTorch autocast keeps FP32 weights and grads instead: 4 + 4 + 8 = 16, the same total)
8-bit Adam (m, v at 1 B each):                                           ≈ 10 B/param
BF16 inference: 2 B/param      FP8: 1      NVFP4: 4 bits + FP8 scale per 16 = 0.5625
```

On top of that come **activations**: everything the forward pass saved for backward, roughly `layers × tokens × hidden × (a few dozen) bytes`. That grows with batch × sequence length.

**Gradient checkpointing** keeps only the inputs to each block and recomputes the rest during backward. Activations fall from O(layers) to about O(1) blocks, for about +33% compute (an extra forward pass: 8N instead of 6N FLOPs per token).

→ used in lessons 29 and 37

## LoRA and QLoRA

Freeze W, and learn a low-rank update (chapter 01: low rank = a few outer products):

```
W' = W + (α/r) · B·A        A: r×d_in (random init),  B: d_out×r (ZERO init → W' = W at step 0)
trainable params per matrix = r · (d_in + d_out)        vs d_in · d_out for full FT
```

- With r = 16 on all 7 linear layers of an 8B model, that's ~44 M trainable parameters (0.5%). Optimizer memory becomes negligible. The frozen base still costs 2 B/param, and activations are still there.
- **QLoRA:** keep the frozen base in **4-bit** (NF4, ~0.5 B/param). Dequantize each layer on the fly in the forward pass, and train BF16 adapters on top. The base never gets gradients, so 4-bit loses little.
- After training, merge `W + (α/r)BA` back into one matrix, then quantize the result for serving (Part 7).

→ used in lessons 29, 30 and 32

## FLOPs, Chinchilla, MFU

```
training compute    C ≈ 6 · N · D       (N params, D tokens; 2ND forward + 4ND backward)
LoRA (frozen base)  C ≈ 4 · N · D       (activation grads still flow through W, no weight grads)
Chinchilla optimum  D ≈ 20 · N          (compute-optimal tokens for pre-training)
MFU                 = (6·N·tokens/s) / peak FLOPS        (model FLOPs utilisation; 40-60% is good)
time                = C / (MFU · peak)
```

**Distillation** in one line: `L = KL( p_teacher(·|x) ‖ p_student(·|x) )` over the vocab, with optional temperature T on both softmaxes. The student matches the teacher's full distribution, not just the top answer. Lesson 32 uses it to recover quality lost to quantization.

→ used in lessons 28, 32 and 33

## Run it

All numbers below were measured on the GPU, except the memory calculator, which is computed. Step times and MFU are sensitive to anything else using the GPU: a run with the GPU busy gave 35% MFU instead of 50%. The table shows the run with the GPU otherwise idle.

**(a) An ill-conditioned least-squares problem**, κ ≈ 1084. The goal is to get within 0.72 of the optimum from a start loss of 7213, using minibatches of 256 ([09_optimizers.md](results/09_optimizers.md)):

| optimizer | best learning rate | steps to target | diverges at |
|---|---|---|---|
| SGD | 1.9/λ_max | 570 | 2.5/λ_max |
| SGD + momentum 0.9 | 1.0/λ_max | 160 | 2.0/λ_max |
| AdamW | 0.1 | 90 | – |

- SGD's best learning rate sits right under the `2/λ_max` limit, and just past it, it **diverges**. That's chapter 03's stability bound, measured.
- Momentum is ~3.5× faster. In theory it's stable up to `2(1+β)/λ_max` ≈ 3.8/λ_max, but minibatch noise lowers that in practice.
- Adam wins because the bad conditioning here is per-coordinate (features with different scales), which is exactly what the √v̂ preconditioner fixes. Real networks are less tidy, but this is why Adam is the default.

**(b) Gradient noise vs batch size** ([09_grad_noise.md](results/09_grad_noise.md)): the error ‖g_B − g‖ goes 986 → 499 → 255 → 127 → 64 for B = 8 → 2048. Each 4× more batch halves the noise, matching the predicted `c/√B` within 4%.

**(c) What fits in ~115 GB** (weights + grads + optimizer only; activations and KV cache are **not** included and come on top) ([09_memory_calculator.md](results/09_memory_calculator.md)):

| model | full FT AdamW | full FT 8-bit Adam | LoRA r=16 | QLoRA r=16 | infer BF16 | infer NVFP4 |
|---|---|---|---|---|---|---|
| 0.6B | 9.5 GB ✅ | 6.0 GB ✅ | 1.4 GB ✅ | 0.5 GB ✅ | 1.2 GB ✅ | 0.3 GB ✅ |
| 8B | 131 GB ❌ | 82 GB ✅ | 17 GB ✅ | 5.3 GB ✅ | 16 GB ✅ | 4.6 GB ✅ |
| 14B | 236 GB ❌ | 148 GB ❌ | 31 GB ✅ | 9.3 GB ✅ | 30 GB ✅ | 8.3 GB ✅ |
| 32B | 524 GB ❌ | 328 GB ❌ | 68 GB ✅ | 21 GB ✅ | 66 GB ✅ | 18 GB ✅ |
| 70B | 1129 GB ❌ | 706 GB ❌ | 144 GB ❌ | 43 GB ✅ | 141 GB ❌ | 40 GB ✅ |

LoRA parameters are counted on all 7 linear layers per block (q, k, v, o, gate, up, down) at `r·(d_in + d_out)` each, using the real Qwen3 / Llama-3 shapes. Adapters cost 16 B per trainable parameter. In short, **one Spark full-fine-tunes up to ~8B (with 8-bit Adam), LoRAs up to ~32B, and QLoRAs 70B.** Two Sparks double that (Part 11).

**(d) Measured memory of one real AdamW step**: a 168 M-parameter residual-MLP stack, FP32 master weights, BF16 autocast, 16,384 tokens ([09_train_memory.md](results/09_train_memory.md)):

| gradient checkpointing | formula 16·N | measured weights + grads + Adam | measured extra at peak (activations) |
|---|---|---|---|
| off | 2.69 GB | 2.75 GB | 7.99 GB |
| on | 2.69 GB | 2.75 GB | 1.87 GB |

- The 16 B/param formula is right within 2%.
- Even this small model's **activations are 3× its whole training state**. On large batches, activations, not weights, are what run you out of memory. Checkpointing cut them 4.3×.

**(e) MFU** ([09_train_mfu.md](results/09_train_mfu.md)):

| checkpointing | step time | model FLOPs (6·N·tokens) | achieved | MFU vs 84 TFLOPS |
|---|---|---|---|---|
| off | 395 ms | 16.5 TFLOP | 41.7 TFLOPS | **50%** |
| on | 488 ms | 16.5 TFLOP | 33.8 TFLOPS | 40% |

The script divides by 84 TFLOPS, lesson 04's first run; against its re-run (90 TFLOPS) the same steps are 46% and 37%. Either way, 45-50% MFU is a normal, healthy number. The rest goes to the optimizer step (memory-bound: it reads and writes 16 B/param), LayerNorm, GELU and the casts. Checkpointing costs ~25% more time for 4.3× less activation memory.

## Cheat sheet

| What | Formula |
|---|---|
| SGD | `θ ← θ − η·g` |
| Momentum | `v ← βv + g; θ ← θ − ηv` |
| Adam moments | `m ← β₁m + (1−β₁)g`, `v ← β₂v + (1−β₂)g²` |
| Bias correction | `m̂ = m/(1−β₁ᵗ)`, `v̂ = v/(1−β₂ᵗ)` |
| AdamW step | `θ ← θ − η(m̂/(√v̂+ε) + λθ)` |
| Stability (GD) | `η < 2/λ_max`; steps ∝ κ (SGD), √κ (momentum) |
| Gradient noise | `∝ 1/√B` |
| Clipping | `g ← g·min(1, c/‖g‖)` |
| Full FT memory | 16 B/param (+ activations) |
| 8-bit Adam | ≈ 10 B/param |
| LoRA | `W + (α/r)BA`, params `r(d_in+d_out)`, B = 0 at init |
| Training FLOPs | `6·N·D` (LoRA ≈ `4·N·D`, + checkpointing ≈ `8·N·D`) |
| Chinchilla | `D ≈ 20·N` |
| MFU | `6·N·(tokens/s) / peak` |
| Distillation | `KL(p_teacher ‖ p_student)` |

## Go deeper

- Kingma & Ba, *Adam* (2014), and Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (AdamW, 2017).
- Hu et al., *LoRA* (2021), and Dettmers et al., *QLoRA* (2023), which introduced NF4 and paged optimizers.
- Hoffmann et al., *Training Compute-Optimal LLMs* ("Chinchilla", 2022). Kaplan et al., *Scaling Laws* (2020), for the 6ND rule.
- Micikevicius et al., *Mixed Precision Training* (2017), on master weights and loss scaling.
- Dettmers et al., *8-bit Optimizers via Block-wise Quantization* (2021).
