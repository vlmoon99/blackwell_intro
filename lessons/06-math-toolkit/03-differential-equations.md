# 06.03 · Differential equations

**Why on the Spark:** you won't solve ODEs by hand here. But training is a discretised ODE (which is why learning rates blow up), Adam and LR schedules are exponential decay, and image and video generators are ODE solvers whose step count *is* their runtime.

```bash
uv run -q lessons/06-math-toolkit/03_differential_equations.py      # ~1 s, CPU only
```

## ODEs and Euler's method

An ordinary differential equation says how something changes: `dx/dt = f(x, t)`, starting from `x(0) = x₀`.

| Method | Update | Error after reaching t = 1 with N steps | Calls to f per step |
|---|---|---|---|
| Euler | `x ← x + h·f(x, t)` | `O(h)` = `O(1/N)`: double N, halve the error | 1 |
| Heun (2nd-order Runge–Kutta) | `k₁ = f(x,t)`, `k₂ = f(x + h·k₁, t+h)`, `x ← x + h·(k₁+k₂)/2` | `O(h²)`: double N, error ÷ 4 | 2 |
| RK4 | 4 stages | `O(h⁴)` | 4 |

Higher order buys accuracy per *call*. When each call is a full neural-network forward pass, that's the whole game.

**Classic solutions to recognise:**
- `dx/dt = −λx` → `x(t) = x₀·e^{−λt}` (exponential decay: EMA, weight decay, LR schedules)
- `d²x/dt² = −ω²x` → `cos(ωt), sin(ωt)` (oscillation: RoPE)
- `dx/dt = A·x` → `x(t) = e^{At}·x₀`. It's stable if every eigenvalue of A has a negative real part.

## Gradient descent is Euler on the gradient flow

The "gradient flow" ODE rolls a ball downhill continuously: `dθ/dt = −∇L(θ)`. One Euler step with `h = lr`:

```
θ ← θ − lr·∇L(θ)          ← exactly gradient descent
```

**Stability.** Near a minimum `L ≈ ½·θᵀHθ`. Along an eigen-direction with curvature λ, each step multiplies the error by `(1 − lr·λ)`:
- `|1 − lr·λ| < 1` ⟺ **`lr < 2/λ_max`**, or the steepest direction blows up;
- the *flattest* direction converges at `(1 − lr·λ_min)` per step, so the step count grows with **`κ = λ_max/λ_min`**.

This is why:
- too high a learning rate diverges *suddenly*, not gradually: you cross the 2/λ_max edge;
- **warmup** helps: curvature is high early in training, so you start small;
- ill-conditioned problems need **adaptive optimizers** (Adam rescales each direction) or **normalisation** (LayerNorm and RMSNorm lower κ).
→ used in lessons 28 and 30

## Momentum is a heavy ball

Momentum adds inertia. In continuous time it's a ball with mass and friction: `θ'' + γ·θ' = −∇L(θ)`, a 2nd-order ODE. Discretised:

```
v ← β·v + ∇L(θ)
θ ← θ − lr·v
```

The ball rolls through flat regions and damps the zig-zag across steep valleys. With the best settings (Polyak), the step count scales with **√κ instead of κ**. AdamW's `β₁ = 0.9` is this velocity term.
→ used in lesson 28

## Exponential decay everywhere

`m_t = β·m_{t−1} + (1−β)·g_t` is an **exponential moving average (EMA)**, the discrete version of `dm/dt = (g − m)/τ`, with memory `τ ≈ 1/(1−β)` steps.

- **Adam** keeps two EMAs: the gradient `m` (β₁ = 0.9, ~10 steps of memory) and its square `v` (β₂ = 0.999, ~1000 steps).
- Starting from 0, an EMA is biased low: `m_t = (1 − βᵗ)·ḡ`. **Bias correction** divides by `(1 − βᵗ)`. Without it, Adam's first ~1000 steps would use a wrongly scaled `v`.
- **Weight decay** `θ ← θ − lr·λ·θ` is Euler on `dθ/dt = −λθ`: pure exponential shrinkage.
- **Cosine and exponential LR schedules**, and EMA copies of model weights (common in diffusion training), are the same idea.
→ used in lessons 28 and 31

## Residual networks are Euler steps

```
h_{l+1} = h_l + f(h_l)      ←→     dh/dt = f(h, t),  step size 1
```

A transformer is about 36 Euler steps of an ODE in hidden-state space. This view (Neural ODEs) explains why depth acts like "time", and why small per-layer updates (pre-norm, small init) keep training stable.

## Diffusion and flow matching: sampling = solving an ODE

Image and video models such as Stable Diffusion 3, FLUX and Wan learn a **velocity field** `v_θ(x, t)` that carries pure noise (t = 0) to data (t = 1):

```
dx/dt = v_θ(x, t),    x(0) ~ N(0, I)    →    x(1) = an image
```

- Every solver step = **one full forward pass of the model** (NFE, number of function evaluations). Generation time ≈ NFE × time per forward pass.
- **Flow matching / rectified flow** trains along *straight* paths `x_t = (1−t)·x₀ + t·x₁`. Straight paths are integrated exactly by Euler, which is why these models need 20 to 50 steps instead of the 1000 the original DDPM used. Distilled "turbo" or "lightning" models straighten the paths further, down to 1 to 4 steps.
- Diffusion with noise added is an **SDE** (stochastic DE). Samplers such as DDIM and DPM-Solver are clever ODE solvers for the matching deterministic flow.
- On GB10, the forward pass is compute-bound (big batches of image tokens), so NFE × FLOPs per step sets the speed. FP8 and NVFP4 help directly.
→ used in lesson 34

## RoPE is rotation

Rotary position embeddings treat each pair of query/key dimensions as a complex number and rotate it by an angle proportional to the position p:

```
(x₁ + i·x₂) · e^{i·p·θⱼ},     θⱼ = base^{−2j/d}   (base = 10,000 to 1,000,000)
```

Then `q_p · k_s` depends only on `p − s`, so attention sees *relative* position. Each pair is an oscillator `d²x/dp² = −θⱼ²x` with its own frequency. Context-extension tricks (NTK scaling, YaRN) change those frequencies.
→ used in lesson 23

## Run it

```bash
uv run -q lessons/06-math-toolkit/03_differential_equations.py
```

Full results: [results/03_differential_equations.md](results/03_differential_equations.md).

**(a) Gradient descent on `L = ½(1·θ₁² + 100·θ₂²)`** (κ = 100), so the stability edge is `lr = 2/λ_max = 0.02`:

| lr / (2/λ_max) | lr | steep factor \|1 − lr·λ_max\| | loss after 200 steps | result |
|---|---|---|---|---|
| 0.5 | 0.0100 | 0.00 | 0.0090 | converges |
| 0.99 | 0.0198 | 0.98 | 0.0156 | converges |
| 1.01 | 0.0202 | 1.02 | **137,700** | diverges |

**(b) Steps until ‖θ‖ < 1e-6:**

| method | lr | β | steps | theory |
|---|---|---|---|---|
| plain GD, best lr = 2/(λ_max+λ_min) | 0.0198 | 0 | 709 | ~κ·ln(1/tol)/2 = 691 |
| heavy ball, optimal lr and β | 0.0331 | 0.669 | **95** | ~√κ·ln(1/tol)/2 = 69 |
| heavy ball, typical β = 0.9 | 0.01 | 0.9 | 264 | |

**(c) EMA of a constant 1, started at 0:** with β = 0.999 it reads 0.095 after 100 steps and 0.63 after 1000. Bias correction `m_t/(1−βᵗ)` gives exactly 1 at every step.

**(d) Sampling `N(0,1) → N(3, 0.2²)` by integrating the exact velocity field.** On the **straight** path, Euler with **1 step** has error 4e-16 (exact up to float rounding). On a **curved** (cosine-schedule) path:

| steps N | Euler NFE | Euler max error | Heun NFE | Heun max error | Euler ratio N/2→N | Heun ratio N/2→N |
|---|---|---|---|---|---|---|
| 1 | 1 | 6.49 | 2 | 25.4 | | |
| 4 | 4 | 0.786 | 8 | 0.400 | 3.06 | 7.68 |
| 8 | 8 | 0.305 | 16 | 0.0612 | 2.58 | 6.54 |
| 16 | 16 | 0.135 | 32 | 0.0114 | 2.26 | 5.39 |
| 32 | 32 | 0.0637 | 64 | 0.00243 | 2.12 | 4.68 |
| 64 | 64 | 0.0310 | 128 | 0.00056 | 2.06 | 4.33 |

What the numbers show:
- **Divergence is a cliff, not a slope.** Going from 0.99× to 1.01× of `2/λ_max` turns a converging run into loss = 137,700. A 2 % change in LR can kill a training run.
- **Momentum turns κ into √κ:** 709 → 95 steps. Even a "default" β = 0.9 is 2.7× faster than the best plain GD.
- **Euler is order 1, Heun is order 2.** The error ratios tend to 2 and 4. At the same budget of 32 model calls, Heun (16 steps) has error 0.011 against Euler's (32 steps) 0.064, about 6× better.
- **Straight paths make sampling nearly free.** It's the same distribution with zero solver error in 1 step. That's why rectified-flow and distilled models generate in a handful of steps.

## Cheat sheet

| Thing | Formula |
|---|---|
| Euler | `x ← x + h·f(x,t)`, error `O(h)` |
| Heun | `x ← x + h·(f(x,t) + f(x+h·f, t+h))/2`, error `O(h²)` |
| Gradient flow | `dθ/dt = −∇L` → GD is Euler with `h = lr` |
| GD stability | `lr < 2/λ_max`, steps `∝ κ = λ_max/λ_min` |
| Heavy ball | `v ← βv + g`, `θ ← θ − lr·v`, steps `∝ √κ` |
| Exponential decay | `dx/dt = −λx` → `x₀e^{−λt}` |
| EMA memory | `≈ 1/(1−β)` steps |
| Adam bias correction | `m̂ = m/(1−β₁ᵗ)`, `v̂ = v/(1−β₂ᵗ)` |
| Residual block | `h ← h + f(h)` = one Euler step |
| Flow sampling | `dx/dt = v_θ(x,t)`, cost = NFE × forward pass |
| RoPE | rotate pairs by `p·θⱼ`, `θⱼ = base^{−2j/d}` |

## Go deeper

- Goh (2017), *Why Momentum Really Works*, Distill, https://distill.pub/2017/momentum/ (interactive, with the √κ result).
- Chen et al. (2018), *Neural Ordinary Differential Equations*, https://arxiv.org/abs/1806.07366
- Lipman et al. (2022), *Flow Matching for Generative Modeling*, https://arxiv.org/abs/2210.02747, and Liu et al. (2022), *Rectified Flow*, https://arxiv.org/abs/2209.03003
- Karras et al. (2022), *Elucidating the Design Space of Diffusion-Based Generative Models*, https://arxiv.org/abs/2206.00364 (diffusion samplers as ODE solvers, Heun in practice).
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*, https://arxiv.org/abs/2104.09864
