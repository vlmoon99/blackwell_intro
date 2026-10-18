"""Lesson 06 · Chapter 03: Differential equations.
(a) Gradient descent = Euler steps on the gradient flow; stability needs lr < 2/λ_max.
(b) Momentum (a heavy ball) vs plain gradient descent: steps to converge.
(c) EMA: exponential decay, its start-up bias, and Adam's bias correction.
(d) Sampling a flow-matching model = solving an ODE: Euler (order 1) vs Heun (order 2)."""
import json
import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from tabulate import tabulate

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "03_differential_equations"
torch.manual_seed(0)
t0 = time.time()
sections, data = [], {}
dt = torch.float64


def table(title, rows, floatfmt=".4g"):
    md = tabulate(rows, headers="keys", tablefmt="github", floatfmt=floatfmt)
    print(f"\n{title}\n{md}")
    sections.append(f"### {title}\n\n{md}\n")
    data[title] = rows


# ---------------------------------------------------------------- (a) GD stability
# L(θ) = ½·(λ1·θ1² + λ2·θ2²): a valley 100× steeper in one direction (condition number κ = 100).
lam = torch.tensor([1.0, 100.0], dtype=dt)
lmax, lmin = lam.max().item(), lam.min().item()
theta0 = torch.tensor([1.0, 1.0], dtype=dt)


def L(th):
    return 0.5 * (lam * th ** 2).sum().item()


def gd(lr, steps, beta=0.0, tol=None):
    th, v = theta0.clone(), torch.zeros(2, dtype=dt)
    for k in range(1, steps + 1):
        g = lam * th                 # ∇L
        v = beta * v + g             # heavy ball: velocity remembers past gradients
        th = th - lr * v             # Euler step: θ ← θ − lr·∇L
        if tol is not None and th.norm().item() < tol:
            return th, k
        if not math.isfinite(th.norm().item()) or th.norm().item() > 1e30:
            return th, k
    return th, steps


rows = []
for frac in [0.5, 0.99, 1.01]:
    lr = frac * 2 / lmax
    th, _ = gd(lr, 200)
    rows.append({"lr / (2/λ_max)": frac, "lr": lr,
                 "steep factor |1 − lr·λ_max|": abs(1 - lr * lmax),
                 "flat factor |1 − lr·λ_min|": abs(1 - lr * lmin),
                 "loss after 200 steps": L(th),
                 "result": "diverges" if L(th) > L(theta0) else "converges"})
table("(a) Gradient descent on a quadratic with λ = (1, 100): stability edge at lr = 2/λ_max = 0.02", rows)

# ---------------------------------------------------------------- (b) momentum
tol = 1e-6
lr_gd = 2 / (lmax + lmin)                                    # best fixed lr for plain GD
_, k_gd = gd(lr_gd, 100000, tol=tol)
kappa = lmax / lmin
lr_hb = 4 / (math.sqrt(lmax) + math.sqrt(lmin)) ** 2        # Polyak's optimal heavy-ball settings
beta_hb = ((math.sqrt(kappa) - 1) / (math.sqrt(kappa) + 1)) ** 2
_, k_hb = gd(lr_hb, 100000, beta=beta_hb, tol=tol)
_, k_hb9 = gd(0.01, 100000, beta=0.9, tol=tol)
table(f"(b) Steps until ‖θ‖ < {tol:g} (κ = {kappa:.0f})", [
    {"method": "plain GD, best lr = 2/(λ_max+λ_min)", "lr": lr_gd, "β": 0.0, "steps": k_gd,
     "theory ~ κ·ln(1/tol)/2": round(kappa * math.log(1 / tol) / 2)},
    {"method": "heavy ball, optimal lr and β", "lr": lr_hb, "β": beta_hb, "steps": k_hb,
     "theory ~ √κ·ln(1/tol)/2": round(math.sqrt(kappa) * math.log(1 / tol) / 2)},
    {"method": "heavy ball, typical β = 0.9", "lr": 0.01, "β": 0.9, "steps": k_hb9, "theory ~ √κ·ln(1/tol)/2": ""},
])

# ---------------------------------------------------------------- (c) EMA and bias correction
rows = []
for beta in [0.9, 0.999]:
    for t in [1, 10, 100, 1000, 10000]:
        m = 1 - beta ** t                      # EMA of a constant signal 1, started at 0
        rows.append({"β": beta, "step t": t, "EMA m_t": m, "bias-corrected m_t/(1−β^t)": m / (1 - beta ** t),
                     "memory ≈ 1/(1−β) steps": round(1 / (1 - beta))})
table("(c) m_t = β·m_{t−1} + (1−β)·g_t with g_t = 1: start-up bias and Adam's fix", rows)

# ---------------------------------------------------------------- (d) flow-matching ODE
# Noise x0 ~ N(0,1) travels to data x1 = μ + σ·x0 ~ N(μ, σ²) along x_t = a(t)·x0 + b(t)·x1.
# The velocity field v(x, t) is what a trained model would output; here we know it exactly,
# so every error below is pure ODE-solver error. NFE = number of model calls.
mu, sigma = 3.0, 0.2
x0 = torch.randn(100_000, dtype=dt)
target = mu + sigma * x0                     # where each sample should land at t = 1
PATHS = {
    # straight line (rectified flow / flow matching):  a = 1 − t,  b = t
    "straight": (lambda t: 1 - t, lambda t: t, lambda t: -1.0, lambda t: 1.0),
    # curved (cosine schedule, like diffusion):        a = cos(πt/2),  b = sin(πt/2)
    "curved": (lambda t: math.cos(math.pi * t / 2), lambda t: math.sin(math.pi * t / 2),
               lambda t: -math.pi / 2 * math.sin(math.pi * t / 2),
               lambda t: math.pi / 2 * math.cos(math.pi * t / 2)),
}


def make_v(a, b, da, db):
    def v(x, t):
        x0_hat = (x - b(t) * mu) / (a(t) + b(t) * sigma)    # which noise sample are we?
        return da(t) * x0_hat + db(t) * (mu + sigma * x0_hat)
    return v


for path, fns in PATHS.items():
    v = make_v(*fns)
    rows = []
    for n in [1, 2, 4, 8, 16, 32, 64]:
        h = 1.0 / n
        xe, xh = x0.clone(), x0.clone()
        for i in range(n):
            t = i * h
            xe = xe + h * v(xe, t)                               # Euler: 1 call / step
            k1 = v(xh, t)                                        # Heun: 2 calls / step
            k2 = v(xh + h * k1, t + h)
            xh = xh + h * (k1 + k2) / 2
        rows.append({"steps N": n, "Euler NFE": n, "Euler max error": (xe - target).abs().max().item(),
                     "Heun NFE": 2 * n, "Heun max error": (xh - target).abs().max().item()})
    if path == "curved":
        for i in range(1, len(rows)):
            rows[i]["Euler ratio N/2→N"] = rows[i - 1]["Euler max error"] / rows[i]["Euler max error"]
            rows[i]["Heun ratio N/2→N"] = rows[i - 1]["Heun max error"] / rows[i]["Heun max error"]
    table(f"(d) {path} path: sampling N(0,1) → N(3, 0.2²) by integrating dx/dt = v(x,t)", rows)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.with_suffix(".md").write_text("\n".join(sections))
OUT.with_suffix(".json").write_text(json.dumps(data, indent=2, default=str))
print(f"\nDone in {time.time() - t0:.1f} s. Saved {OUT.with_suffix('.md')}")
