# 06.01 · Linear algebra

**Why on the Spark:** almost every FLOP GB10 does for AI is a matrix multiply. Shapes tell you the cost, layouts tell you the speed, and SVD and rotations are the tools behind LoRA and modern 4-bit quantization.

```bash
uv run -q lessons/06-math-toolkit/01_linear_algebra.py      # ~10 s
```

## Vectors

A vector `x ∈ ℝⁿ` is a list of n numbers. In a transformer, one token's hidden state is a vector (n = 4096 in Qwen3-8B).

| Operation | Formula | Meaning |
|---|---|---|
| Dot product | `x·y = Σᵢ xᵢyᵢ = ‖x‖‖y‖cos θ` | How much two vectors point the same way. One multiply-add per element |
| L2 norm | `‖x‖₂ = √(Σ xᵢ²)` | Length. RMSNorm divides by `‖x‖₂/√n` |
| L1 norm | `‖x‖₁ = Σ |xᵢ|` | Used for sparsity penalties |
| L∞ norm | `‖x‖∞ = max |xᵢ|` | **The one quantization cares about**: the biggest value sets the scale |
| Cosine similarity | `cos θ = x·y / (‖x‖‖y‖)` | Embedding search, and comparing a quantized layer's output with the original |
| RMS | `‖x‖₂ / √n` | The "typical" size of an entry |

The ratio `‖x‖∞ / rms(x)` (the **crest factor**) tells you how hard a vector is to quantize. A 4-bit grid has only 16 levels, and if one value is 77× the typical value, the typical values get squeezed into the few levels near zero.
→ used in lessons 15 and 20

## Matrices and matmul

`W ∈ ℝ^{m×n}` maps `ℝⁿ → ℝᵐ`. A linear layer is `y = W·x + b`; for a whole batch of tokens stacked as rows, `Y = X·Wᵀ + b`.

```
C[M,N] = A[M,K] · B[K,N]        C[i,j] = Σₖ A[i,k]·B[k,j]
FLOPs  = 2·M·N·K                (one multiply + one add per (i, j, k))
bytes  ≥ (M·K + K·N + M·N) · bytes_per_value
```

- **K** is the *reduction* (inner) dimension and disappears in the output. Block scales in NVFP4 and MX run along K, because that's where values get summed together.
- `(AB)ᵀ = BᵀAᵀ`, `(AB)C = A(BC)`, but `AB ≠ BA`.
- Order matters for cost: `(A·B)·x` costs `2·M·K·N + 2·M·N`, while `A·(B·x)` costs only `2·K·N + 2·M·K`. LoRA uses this: compute `B·(A·x)` and never build `B·A`.
- A linear layer on a batch of T tokens: `FLOPs = 2·T·d_in·d_out`. Summed over a model this gives the **2·N_params FLOPs per token** rule.
→ used in lessons 02, 08, 16 and 26

## Memory layout

A matrix is one flat array in memory.
- **Row-major** (C, PyTorch): `A[i,j]` lives at `i·stride₀ + j`, so neighbours along a row are next to each other.
- **Column-major** (Fortran, the original cuBLAS): neighbours along a column are next to each other.
- `A.T` in PyTorch just swaps the strides: no data moves and it costs nothing. `.contiguous()` actually copies the data.
- **K-major** means the K dimension is contiguous for *both* operands. FP8 and FP4 tensor cores require it, which is why lesson 04 passes `b.T` ("TN" layout).
- Reading memory in order (coalesced) is fast; jumping around is slow. Most kernel tuning is about this.
→ used in lessons 04, 08, 10 and 13

## Broadcasting and einsum

Broadcasting stretches size-1 dimensions: `[B,T,D] + [D]` adds the bias to every token.
`einsum` names every axis, so shapes can't get mixed up:

```python
torch.einsum("td,od->to", X, W)          # Y = X·Wᵀ           (linear layer)
torch.einsum("bhqd,bhkd->bhqk", Q, K)    # S = Q·Kᵀ per head  (attention scores)
torch.einsum("bhqk,bhkd->bhqd", P, V)    # O = P·V            (attention output)
```

A letter that appears in the inputs but not in the output is summed over: that's the K dimension.

## Attention is two matmuls and a softmax

```
Q = X·W_qᵀ, K = X·W_kᵀ, V = X·W_vᵀ            shapes [B, H, S, d]   (d = head dim, e.g. 128)
S = Q·Kᵀ / √d                                 [B, H, S, S]   scores
P = softmax(S + causal_mask)                   each row sums to 1
O = P·V                                        [B, H, S, d]
FLOPs ≈ 4·B·H·S²·d                             (2 matmuls)  → grows with S², the long-context cost
```

- `/√d`: if q and k have unit-variance entries, `q·k` has variance d. Dividing keeps the scores around 1, so softmax doesn't saturate.
- **GQA** (grouped-query attention): many Q heads share one K/V head (Qwen3-8B: 32 Q heads, 8 KV heads). It shrinks the KV cache 4×.
- During decode, S_q = 1. Attention becomes a matrix-*vector* product over the KV cache: memory-bound (lesson 02).
→ used in lessons 23 and 24

## Rank, outer products, SVD

- The **outer product** `u·vᵀ` is an m×n matrix of rank 1. A rank-r matrix is a sum of r of them.
- **Rank** is the number of independent directions. `rank(B·A) ≤ r` if `B` is m×r and `A` is r×n.
- **SVD**: any matrix is `W = U·Σ·Vᵀ = Σᵢ σᵢ·uᵢ·vᵢᵀ`, where U and V are orthogonal and the singular values are `σ₁ ≥ σ₂ ≥ … ≥ 0`.
- **Eckart–Young**: the best rank-r approximation keeps the top r terms, with error `‖W − W_r‖_F = √(Σ_{i>r} σᵢ²)`.
- `‖W‖₂ = σ₁` (the most W can stretch a vector) and `‖W‖_F = √(Σ σᵢ²)`.

**LoRA** freezes W and learns a low-rank update: `W' = W + (α/r)·B·A`, with `B ∈ ℝ^{d_out×r}` and `A ∈ ℝ^{r×d_in}`. It adds `r·(d_in + d_out)` parameters instead of `d_in·d_out`. The bet is that the *change* a fine-tune needs is low-rank, even when W itself is not.
→ used in lessons 29, 30 and 32

## Eigenvalues (briefly)

For a square symmetric matrix, `A·v = λ·v`, so `A = Q·Λ·Qᵀ` with orthogonal Q. Then:
- the **condition number** is `κ = λ_max / λ_min`. A large κ means a long thin valley, so gradient descent is slow and float errors get amplified (chapter 03);
- the **Hessian** H of a loss is symmetric. Its eigenvalues are the curvature in each direction, which tells you which weight errors hurt (chapter 02, GPTQ);
- `XᵀX` (the covariance of calibration activations) has eigenvalues `= σᵢ(X)²`.
→ used in lessons 18 and 20

## Orthogonal matrices and the Hadamard trick

Q is **orthogonal** if `Qᵀ·Q = I`. It is a rotation or reflection: it keeps lengths and dot products, and `Q⁻¹ = Qᵀ`.

That makes this identity free to insert into any linear layer:

```
y = W·x = (W·Q)·(Qᵀ·x)        → quantize W·Q and Qᵀ·x instead of W and x
```

The **Hadamard matrix** (entries ±1/√n, built recursively as `H₂ₙ = [[H, H], [H, −H]] / √2`) is the favourite Q. It mixes every input dimension into every output dimension, so one huge outlier channel gets smeared across all n channels. The max shrinks toward the RMS, which is exactly what a 4-bit grid wants. Applying it costs `O(n log n)` with the fast Walsh–Hadamard transform. This is the idea behind **QuaRot** and **SpinQuant**, which learns Q instead.
→ used in lessons 20 and 21

## Run it

```bash
uv run -q lessons/06-math-toolkit/01_linear_algebra.py
```

Full results: [results/01_linear_algebra.md](results/01_linear_algebra.md).

**(a) Low-rank approximation** of a 4096×4096 matrix with singular values `∝ i^-0.8`:

| rank r | energy kept % | rel. error ‖W−W_r‖/‖W‖ | params (B·A) | % of full W |
|---|---|---|---|---|
| 8 | 80.2 | 0.445 | 65,536 | 0.39 |
| 32 | 91.4 | 0.293 | 262,144 | 1.56 |
| 128 | 96.5 | 0.187 | 1,048,576 | 6.25 |
| 512 | 98.8 | 0.111 | 4,194,304 | 25 |
| 2048 | 99.7 | 0.051 | 16,777,216 | 100 |

Eckart–Young check (r = 128): `‖W−W_r‖ = 0.28131`, `√Σ dropped σ² = 0.28144`. They match up to FP32 rounding.

LoRA rank 16 on a Qwen3-8B `q_proj` (4096×4096) adds 131,072 parameters, **0.78 %** of the layer. On `up_proj` (12288×4096) it's 0.52 %.

**(b) 4-bit `W·x` with 8 outlier input channels (×50)**, with both W and X quantized:

| activations X | max \|x\| | rms x | max/rms | INT4 per-row error % | NVFP4 error % |
|---|---|---|---|---|---|
| plain | 189.2 | 2.45 | 77.2 | **43.8** | 11.8 |
| Hadamard-rotated | 11.7 | 2.45 | 4.8 | **20.5** | 13.7 |

**(c) einsum attention vs `F.scaled_dot_product_attention`** (causal, `[2, 8, 256, 64]`): max difference `1.3e-6` (FP32 rounding), and every softmax row sums to 1.

What the numbers show:
- **Low rank is cheap but lossy for a full matrix.** Rank 128 keeps 96.5 % of the energy for 6 % of the parameters. That's why LoRA works for small *updates*, and why nobody compresses whole weight matrices this way.
- **The rotation leaves the exact answer unchanged** (error 1.6e-6) and **cuts max/rms from 77 to 4.8**, because the outliers are spread over all 4096 channels.
- **With one scale per row (INT4), the rotation halves the error, 44 % → 20 %.** With NVFP4 it doesn't help at all (11.8 % → 13.7 %). NVFP4's 16-value blocks already give each outlier channel its own scale, so the outliers only damage their own block. The rotation turns the data into a Gaussian with a fixed 4-bit error everywhere. **Fine-grained block scales and rotations solve the same problem**, so the gain from rotating is much smaller for NVFP4 than for per-channel INT4. Lesson 21 tests this on real models.
- These are random matrices: the worst case, not real model weights.

## Cheat sheet

| Thing | Formula |
|---|---|
| Matmul cost | `2·M·N·K` FLOPs |
| Linear layer, T tokens | `2·T·d_in·d_out` FLOPs |
| Forward pass, whole model | `≈ 2·N_params` FLOPs per token |
| Attention scores + output | `≈ 4·B·H·S²·d` FLOPs |
| Transpose rules | `(AB)ᵀ = BᵀAᵀ`, `(Aᵀ)⁻¹ = (A⁻¹)ᵀ` |
| Cosine similarity | `x·y / (‖x‖‖y‖)` |
| Crest factor | `‖x‖∞ / rms(x)` (lower = easier to quantize) |
| SVD | `W = U·Σ·Vᵀ = Σ σᵢ uᵢ vᵢᵀ` |
| Best rank-r error | `√(Σ_{i>r} σᵢ²)` |
| LoRA | `W + (α/r)·B·A`, extra params `r·(d_in + d_out)` |
| Orthogonal | `QᵀQ = I`, so `W·x = (WQ)(Qᵀx)` |
| Condition number | `κ = λ_max/λ_min` (or `σ_max/σ_min`) |

## Go deeper

- Gilbert Strang, *Linear Algebra and Learning from Data* (MIT 18.065, lectures on OCW): the linear algebra of deep learning in one course.
- 3Blue1Brown, *Essence of Linear Algebra*: the geometric intuition, in short videos.
- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*, https://arxiv.org/abs/2106.09685
- Ashkboos et al. (2024), *QuaRot*, https://arxiv.org/abs/2404.00456, and Liu et al. (2024), *SpinQuant*, https://arxiv.org/abs/2405.16406
- The PyTorch docs for `torch.einsum` and `Tensor.stride()`: try `x.T.stride()` to see that a transpose moves no data.
