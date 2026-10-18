# 06.02 · Calculus

**Why on the Spark:** training and fine-tuning are "follow the gradient", and backprop is just the chain rule. The 2nd-order Taylor term (the Hessian) is how GPTQ decides how to round weights, and the straight-through estimator is how quantization-aware training gets gradients through `round()`.

```bash
uv run -q lessons/06-math-toolkit/02_calculus.py      # ~5 s
```

## Derivatives and gradients

| Concept | Formula | Meaning |
|---|---|---|
| Derivative | `f'(x) = lim (f(x+h) − f(x))/h` | Slope: how fast f changes when x changes |
| Partial derivative | `∂f/∂xᵢ` | Slope along one input, all others fixed |
| Gradient | `∇f = (∂f/∂x₁, …, ∂f/∂xₙ)` | Points uphill, steepest direction. Same shape as the parameters |
| Directional derivative | `D_u f = ∇f · u` | Slope along direction u. Largest when u ∥ ∇f |
| Linear approximation | `f(x + δ) ≈ f(x) + ∇f·δ` | Valid for small δ |

**Gradient descent:** `θ ← θ − lr·∇L(θ)`. Step against the gradient, which is downhill.

Rules you'll use without thinking: `(fg)' = f'g + fg'`, `(eˣ)' = eˣ`, `(log x)' = 1/x`, `(xⁿ)' = n·xⁿ⁻¹`, `σ'(x) = σ(x)(1 − σ(x))` where `σ(x) = 1/(1 + e⁻ˣ)`.

## The chain rule is backprop

If `L = f(g(x))`, then `dL/dx = f'(g(x)) · g'(x)`. A network is a long chain:

```
x → [layer 1] → h₁ → [layer 2] → h₂ → … → logits → loss L
```

Backprop walks the chain backwards. At every layer it receives `δ = ∂L/∂(output)`, the "upstream gradient", and produces two things:
1. the gradient for that layer's weights, which the optimizer uses;
2. `∂L/∂(input)`, which it passes back to the previous layer.

That's why training costs about **3× the forward FLOPs**: the forward pass, then two matmuls per layer on the way back. With activation recomputation it's 4×.
→ used in lessons 28 and 31

## Jacobians and vector-Jacobian products

For `y = f(x)` with `x ∈ ℝⁿ` and `y ∈ ℝᵐ`, the **Jacobian** is the m×n matrix `J[i,j] = ∂yᵢ/∂xⱼ`.

Autograd never builds J, which can be huge. Starting from a scalar loss, it only computes the **vector-Jacobian product**:

```
∂L/∂x = (∂L/∂y) · J        (a row vector times J: same cost as the forward op)
```

This is "reverse mode". For a linear layer `Y = X·Wᵀ` (X: [T, d_in], W: [d_out, d_in]) and upstream `δ = ∂L/∂Y` ([T, d_out]):

```
∂L/∂W = δᵀ · X          [d_out, d_in]    "error × input"
∂L/∂X = δ · W           [T, d_in]        passed to the previous layer
∂L/∂b = Σ_tokens δ
```

Each is one more matmul with the same shapes as the forward pass, so the same tensor cores and the same FLOP count.
→ used in lessons 28 and 29

## Gradients of the common pieces

| Piece | Forward | Local derivative |
|---|---|---|
| ReLU | `max(0, z)` | `1 if z > 0 else 0` |
| Sigmoid | `σ(z)` | `σ(z)(1 − σ(z))` |
| SiLU / Swish (Qwen, Llama MLPs) | `z·σ(z)` | `σ(z)·(1 + z·(1 − σ(z)))` |
| GELU (tanh approx.) | `½z(1 + tanh(√(2/π)(z + 0.044715z³)))` | Smooth, ≈ ReLU for large \|z\| |
| tanh | `tanh z` | `1 − tanh² z` |
| Softmax + cross-entropy | `L = −log pᵧ`, `p = softmax(z)` | **`∂L/∂z = p − onehot(y)`** |
| RMSNorm | `y = g · x / rms(x)` | Gradient is projected to remove the part along x, then scaled by `g/rms` |
| Residual | `y = x + f(x)` | `∂y/∂x = I + ∂f/∂x`, so the gradient always has a direct path |

`p − y` is the most important line in deep learning. The gradient for every logit is "predicted probability minus what it should have been". It's bounded in [−1, 1] and cheap.

The residual's `I + …` is why 36- to 100-layer transformers train at all: gradients don't vanish through the skip connections.
→ used in lessons 23 and 28

## Taylor expansion and the Hessian

Expand a loss around the current weights θ, with a small change δ:

```
L(θ + δ) ≈ L(θ) + gᵀδ + ½·δᵀHδ           g = ∇L,  H = ∇²L (Hessian: H[i,j] = ∂²L/∂θᵢ∂θⱼ)
```

- H is symmetric. Its eigenvalues are the curvature along each direction (chapter 01).
- **At a trained model, g ≈ 0.** So the cost of a small weight perturbation, such as *quantization error*, is dominated by `½·δᵀHδ`.
- Errors along high-curvature directions are expensive; along flat directions they're nearly free. That's the core idea of **Optimal Brain Surgeon** and **GPTQ**.

**GPTQ for one linear layer.** Minimise the layer's output error on calibration inputs X ([T, d_in]):

```
E(δ) = ‖δ · Xᵀ‖² = δ · (XᵀX) · δᵀ   →   H = 2·XᵀX      (exact: this loss is quadratic)
```

GPTQ rounds the weights one column at a time and, after each one, nudges the not-yet-rounded weights to cancel the error, using `H⁻¹`. The 128 to 512 calibration samples you feed GPTQ, AWQ or ModelOpt are there to estimate `XᵀX`.
→ used in lessons 18 and 20

## The straight-through estimator (STE)

`round(x)` is a staircase: its derivative is 0 almost everywhere. Backprop through a fake-quantized layer would give zero gradients and nothing would learn.

STE: use `round` on the forward pass, but **pretend it's the identity on the backward pass**:

```python
x_q = x + (round(x) - x).detach()     # forward = round(x), gradient = 1
```

This is how **quantization-aware training (QAT)** works: the forward pass sees 4-bit weights, while the backward pass updates the full-precision "shadow" weights.
→ used in lessons 31 and 32

## Run it

```bash
uv run -q lessons/06-math-toolkit/02_calculus.py
```

Full results: [results/02_calculus.md](results/02_calculus.md).

**(a) Backprop by hand** for a 2-layer MLP (SiLU, softmax cross-entropy, float64), compared with `torch.autograd`:

| parameter | shape | max \|manual − autograd\| |
|---|---|---|
| W1 | (256, 128) | 6.9e-18 |
| b1 | (256,) | 3.5e-18 |
| W2 | (10, 256) | 2.1e-17 |
| b2 | (10,) | 1.4e-17 |

**(b) Finite differences** `(L(w+h) − L(w−h)) / 2h` vs autograd, for W1[0,0]:

| h | relative difference |
|---|---|
| 1e-2 | 1.1e-5 |
| 1e-4 | **1.3e-9** |
| 1e-6 | 2.1e-8 |

**(c) Quantizing the weights of a trained model** (multinomial logistic regression at its optimum, ‖g‖ = 6.6e-8), rounding to a uniform grid:

| grid step Δ | measured ΔL | 1st order `gᵀδ` | 2nd order `½δᵀHδ` | predicted / measured |
|---|---|---|---|---|
| 0.5 | 0.06256 | 1.3e-8 | 0.06285 | 1.005 |
| 0.25 | 0.01711 | 4.9e-9 | 0.01714 | 1.002 |
| 0.1 | 0.003288 | −2.9e-10 | 0.003311 | 1.007 |
| 0.05 | 0.000748 | −5.1e-10 | 0.000748 | 1.000 |
| 0.02 | 0.000120 | 1.2e-11 | 0.000120 | 1.000 |

**(d) Same-size weight error (‖δ‖ = 0.01), different cost** for one linear layer, with `H = 2XᵀX` and λ_max/λ_min = 11,165:

| error direction | output error Σ(δ·x)² |
|---|---|
| top eigenvector of H | 0.2187 |
| random direction | 0.0206 |
| bottom eigenvector of H | 0.0000196 |

**(e) STE:** `d round(x)/dx` from autograd = `[0, 0, 0]`; with STE = `[1, 1, 1]`.

What the numbers show:
- **Backprop is exactly the chain rule.** Four matmuls written by hand match autograd to 1e-17, the float64 rounding floor.
- **Finite differences have a sweet spot.** If h is too big, the curvature term leaks in; if it's too small, float rounding dominates (1e-6 is worse than 1e-4). That's why autograd exists.
- **At an optimum, the loss increase is purely ½δᵀHδ.** The 1st-order term is 10⁶× smaller, and the quadratic prediction is within 1 % even for coarse grids.
- **Where the error points matters 10,000×.** The same-size error costs 11,165× more along H's top direction than its bottom one. GPTQ exploits this by pushing rounding error into the cheap directions.

## Cheat sheet

| Thing | Formula |
|---|---|
| Gradient step | `θ ← θ − lr·∇L` |
| Chain rule | `dL/dx = (dL/dy)·(dy/dx)` |
| Reverse mode | `∂L/∂x = (∂L/∂y)·J` (vector-Jacobian product) |
| Linear layer `Y = XWᵀ` | `∂L/∂W = δᵀX`, `∂L/∂X = δW`, `∂L/∂b = Σδ` |
| Softmax + CE | `∂L/∂z = p − onehot(y)` |
| SiLU' | `σ(z)(1 + z(1 − σ(z)))` |
| Training cost | `≈ 3×` forward FLOPs (`6·N` per token) |
| Taylor, 2nd order | `L(θ+δ) ≈ L + gᵀδ + ½δᵀHδ` |
| GPTQ layer Hessian | `H = 2·XᵀX` |
| Central difference | `(f(x+h) − f(x−h))/2h`, error `O(h²)` |
| STE | `x + (round(x) − x).detach()` |

## Go deeper

- Andrej Karpathy, *micrograd* and "The spelled-out intro to neural networks and backpropagation": backprop built from scratch in about 100 lines.
- Baydin et al. (2018), *Automatic Differentiation in Machine Learning: a Survey*, https://arxiv.org/abs/1502.05767
- Frantar et al. (2022), *GPTQ*, https://arxiv.org/abs/2210.17323, and Hassibi & Stork (1993), *Optimal Brain Surgeon*.
- Bengio, Léonard & Courville (2013), *Estimating or Propagating Gradients Through Stochastic Neurons*, https://arxiv.org/abs/1308.3432 (the straight-through estimator).
- The PyTorch docs for `torch.autograd.functional.jacobian` and `hessian`, to see the full matrices on small problems.
