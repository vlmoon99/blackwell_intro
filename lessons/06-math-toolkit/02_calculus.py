"""Lesson 06 · Chapter 02: Calculus.
(a) Backprop by hand for a 2-layer MLP (SiLU + softmax cross-entropy) vs torch.autograd.
(b) Finite-difference gradient check.
(c) Taylor / Hessian: predicted loss increase from quantizing weights vs measured.
(d) Why H = 2·XᵀX: the same-size error costs more along directions the data uses a lot.
(e) The straight-through estimator: round() has zero gradient, STE passes it through."""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from tabulate import tabulate

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "02_calculus"
torch.manual_seed(0)
dev = "cuda"
t0 = time.time()
sections, data = [], {}


def table(title, rows, floatfmt=".4g"):
    md = tabulate(rows, headers="keys", tablefmt="github", floatfmt=floatfmt)
    print(f"\n{title}\n{md}")
    sections.append(f"### {title}\n\n{md}\n")
    data[title] = rows


# ---------------------------------------------------------------- (a) manual backprop
B, D, Hd, C = 64, 128, 256, 10
dt = torch.float64                        # float64 so differences are pure maths, not rounding
x = torch.randn(B, D, device=dev, dtype=dt)
y = torch.randint(0, C, (B,), device=dev)
W1 = (torch.randn(Hd, D, device=dev, dtype=dt) / D ** 0.5).requires_grad_()
b1 = torch.zeros(Hd, device=dev, dtype=dt, requires_grad=True)
W2 = (torch.randn(C, Hd, device=dev, dtype=dt) / Hd ** 0.5).requires_grad_()
b2 = torch.zeros(C, device=dev, dtype=dt, requires_grad=True)


def forward(W1, b1, W2, b2):
    z = x @ W1.T + b1          # [B, Hd]
    a = F.silu(z)              # SiLU(z) = z·σ(z)
    logits = a @ W2.T + b2     # [B, C]
    return z, a, logits, F.cross_entropy(logits, y)


z, a, logits, loss = forward(W1, b1, W2, b2)
loss.backward()

with torch.no_grad():
    # dL/dlogits for mean cross-entropy: (softmax − one_hot) / B
    p = logits.softmax(-1)
    dlogits = (p - F.one_hot(y, C).to(dt)) / B
    dW2 = dlogits.T @ a                     # ∂L/∂W = δᵀ·input   ([C,B]·[B,Hd])
    db2 = dlogits.sum(0)
    da = dlogits @ W2                       # pass δ back through the layer: δ·W
    s = torch.sigmoid(z)
    dz = da * (s * (1 + z * (1 - s)))       # SiLU'(z) = σ(z)·(1 + z·(1 − σ(z)))
    dW1 = dz.T @ x
    db1 = dz.sum(0)

rows = [{"parameter": n, "shape": str(tuple(g.shape)),
         "max |manual − autograd|": (m - g).abs().max().item(),
         "max |grad|": g.abs().max().item()}
        for n, m, g in [("W1", dW1, W1.grad), ("b1", db1, b1.grad),
                        ("W2", dW2, W2.grad), ("b2", db2, b2.grad)]]
table("(a) Hand-written backprop vs torch.autograd (float64)", rows)

# ---------------------------------------------------------------- (b) finite differences
rows = []
with torch.no_grad():
    for idx in [(0, 0), (17, 5), (100, 127)]:
        for h in [1e-2, 1e-4, 1e-6]:
            Wp, Wm = W1.detach().clone(), W1.detach().clone()
            Wp[idx] += h
            Wm[idx] -= h
            fd = (forward(Wp, b1, W2, b2)[3] - forward(Wm, b1, W2, b2)[3]) / (2 * h)
            g = W1.grad[idx]
            rows.append({"W1 entry": str(idx), "h": h, "autograd": g.item(),
                         "central diff": fd.item(), "rel. diff": abs(fd - g).item() / abs(g).item()})
table("(b) Central difference (L(w+h) − L(w−h)) / 2h vs autograd", rows)

# ---------------------------------------------------------------- (c) Taylor / Hessian
# Multinomial logistic regression trained to its optimum, so the gradient ≈ 0 and the
# loss change from a small weight change δ is almost purely ½·δᵀHδ.
N, F_, K = 4096, 32, 4
Xc = torch.randn(N, F_, device=dev, dtype=dt) @ torch.randn(F_, F_, device=dev, dtype=dt) / F_ ** 0.5
W_true = torch.randn(K, F_, device=dev, dtype=dt)
yc = torch.distributions.Categorical(logits=Xc @ W_true.T).sample()

w = torch.zeros(K * F_, device=dev, dtype=dt, requires_grad=True)


def L(wflat):
    return F.cross_entropy(Xc @ wflat.view(K, F_).T, yc) + 1e-3 * wflat.pow(2).sum()


opt = torch.optim.LBFGS([w], max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14,
                        line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    l = L(w)
    l.backward()
    return l


opt.step(closure)
w_opt = w.detach()
wv = w_opt.clone().requires_grad_()
g = torch.autograd.grad(L(wv), wv)[0]
Hm = torch.autograd.functional.hessian(L, w_opt)       # [128, 128]
L0 = L(w_opt).item()
rows = []
for step in [0.5, 0.25, 0.1, 0.05, 0.02]:
    w_q = (w_opt / step).round() * step                   # round-to-nearest on a uniform grid
    d = w_q - w_opt
    lin = (g @ d).item()
    quad = 0.5 * (d @ Hm @ d).item()
    meas = L(w_q).item() - L0
    rows.append({"grid step Δ": step, "‖δ‖": d.norm().item(),
                 "measured ΔL": meas, "gᵀδ (1st order)": lin,
                 "½δᵀHδ (2nd order)": quad, "predicted / measured": (lin + quad) / meas})
table(f"(c) Quantizing a trained model's weights: measured loss increase vs Taylor "
      f"(‖g‖ = {g.norm().item():.1e} at the optimum)", rows)

# ---------------------------------------------------------------- (d) H = 2·XᵀX
# For one linear layer the GPTQ objective is ‖δ·Xᵀ‖² summed over calibration tokens,
# whose Hessian is exactly H = 2·XᵀX. Its eigenvectors say which weight errors are expensive.
Xcal = torch.randn(2048, 64, device=dev, dtype=dt) * torch.logspace(0, -2, 64, device=dev, dtype=dt)
Hl = 2 * Xcal.T @ Xcal
evals, evecs = torch.linalg.eigh(Hl)
rows = []
for name, v in [("top eigenvector (λ_max)", evecs[:, -1]), ("random direction", None),
                ("bottom eigenvector (λ_min)", evecs[:, 0])]:
    if v is None:
        v = torch.randn(64, device=dev, dtype=dt)
        v = v / v.norm()
    delta = 0.01 * v                                         # same size error, ‖δ‖ = 0.01
    meas = (Xcal @ delta).pow(2).sum().item()                # Σ_tokens (δ·x)²
    rows.append({"error direction (‖δ‖ = 0.01)": name, "output error Σ(δ·x)²": meas,
                 "½δᵀHδ": 0.5 * (delta @ Hl @ delta).item()})
table(f"(d) Same-size weight error, different cost (λ_max/λ_min of H = "
      f"{(evals[-1] / evals[0]).item():.0f})", rows)

# ---------------------------------------------------------------- (e) straight-through estimator
xs = torch.tensor([0.3, 1.6, -2.4], device=dev, requires_grad=True)
torch.round(xs).sum().backward()
g_round = xs.grad.clone()
xs.grad = None
(xs + (torch.round(xs) - xs).detach()).sum().backward()   # forward = round, backward = identity
table("(e) Gradient of round(x): plain vs straight-through estimator",
      [{"x": str([0.3, 1.6, -2.4]), "d round/dx (autograd)": str(g_round.tolist()),
        "STE gradient": str(xs.grad.tolist())}])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.with_suffix(".md").write_text("\n".join(sections))
OUT.with_suffix(".json").write_text(json.dumps(data, indent=2, default=str))
print(f"\nDone in {time.time() - t0:.1f} s. Saved {OUT.with_suffix('.md')}")
