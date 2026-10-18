"""Lesson 06 · Chapter 04: Probability.

Three small experiments on the GPU:
  (a) the std of a dot product grows like sqrt(K), which is why init uses 1/sqrt(fan_in) and attention divides by sqrt(d)
  (b) the entropy of softmax(logits / T) vs temperature, and how many tokens top-p keeps
  (c) stochastic rounding vs round-to-nearest when adding many tiny increments in BF16
"""
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
from tabulate import tabulate

OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
dev = "cuda"
torch.manual_seed(0)
report = []


def table(rows, title):
    md = tabulate(rows, headers="keys", tablefmt="github")
    print(f"\n{title}\n{md}")
    report.append(f"### {title}\n\n{md}\n")
    return rows


# ---------------------------------------------------------------- (a) sqrt(K)
rows = []
for K in [16, 64, 256, 1024, 4096, 16384]:
    a = torch.randn(20_000, K, device=dev)
    b = torch.randn(20_000, K, device=dev)
    dot = (a * b).sum(-1)
    rows.append({"K": K, "std(a·b)": f"{dot.std().item():.2f}", "sqrt(K)": f"{math.sqrt(K):.2f}",
                 "std(a·b / sqrt(K))": f"{(dot / math.sqrt(K)).std().item():.3f}"})
    del a, b
table(rows, "(a1) Dot product of K standard-normal pairs: std grows like sqrt(K)")

# 50 random linear+ReLU layers, width 1024, three init scales
rows = []
width, depth = 1024, 50
x0 = torch.randn(4096, width, device=dev)
for name, scale in [("std = 1 (naive)", 1.0), ("std = 1/sqrt(n) (Xavier/LeCun)", 1 / math.sqrt(width)),
                    ("std = sqrt(2/n) (Kaiming, for ReLU)", math.sqrt(2 / width))]:
    g = torch.Generator(device=dev).manual_seed(1)
    x = x0.clone()
    stds = []
    for _ in range(depth):
        W = torch.randn(width, width, device=dev, generator=g) * scale
        x = torch.relu(x @ W)
        stds.append(x.std().item())
    fmt = lambda v: f"{v:.3g}"
    rows.append({"init": name, "layer 1": fmt(stds[0]), "layer 10": fmt(stds[9]), "layer 25": fmt(stds[24]),
                 "layer 50": fmt(stds[49])})
table(rows, "(a2) Activation std through 50 random Linear+ReLU layers (width 1024)")

# ---------------------------------------------------------------- (b) temperature / top-p
V = 32000
# realistic-ish logits: a few strong candidates on top of a broad gaussian background
logits = torch.randn(512, V, device=dev) * 2.0
top = torch.randint(0, V, (512, 5), device=dev)
logits.scatter_(1, top, logits.gather(1, top) + torch.tensor([14.0, 13.0, 12.5, 11.5, 11.0], device=dev))


def entropy_bits(p):
    return -(p * torch.log2(p.clamp_min(1e-30))).sum(-1)


def top_p_count(p, top_p):
    s, _ = p.sort(-1, descending=True)
    c = s.cumsum(-1)
    return ((c - s) < top_p).sum(-1).float()  # tokens needed to reach top_p mass


rows = []
for T in [0.0, 0.3, 0.7, 1.0, 1.5, 2.0]:
    if T == 0.0:
        rows.append({"temperature": "0 (greedy)", "entropy (bits)": "0.00", "2^H (effective choices)": "1",
                     "p(top-1)": "1.000", "tokens kept by top-p 0.9": "1", "tokens kept by top-p 0.95": "1"})
        continue
    p = torch.softmax(logits / T, -1)
    H = entropy_bits(p).mean().item()
    rows.append({"temperature": T, "entropy (bits)": f"{H:.2f}", "2^H (effective choices)": f"{2 ** H:.1f}",
                 "p(top-1)": f"{p.max(-1).values.mean().item():.3f}",
                 "tokens kept by top-p 0.9": f"{top_p_count(p, 0.9).mean().item():.0f}",
                 "tokens kept by top-p 0.95": f"{top_p_count(p, 0.95).mean().item():.0f}"})
table(rows, f"(b) Softmax over a {V}-token vocab, averaged over 512 positions")

# ---------------------------------------------------------------- (c) stochastic rounding
def to_bf16_rtn(x):
    return x.to(torch.bfloat16).float()


def to_bf16_sr(x, gen):
    # add uniform random bits below the BF16 mantissa, then truncate: E[result] = x
    bits = x.view(torch.int32)
    noise = torch.randint(0, 1 << 16, x.shape, device=x.device, generator=gen, dtype=torch.int32)
    return ((bits + noise) & ~0xFFFF).view(torch.float32)


steps, inc = 10_000, 1e-3
n_runs = 4096
gen = torch.Generator(device=dev).manual_seed(2)
acc_rtn = torch.ones(n_runs, device=dev)
acc_sr = torch.ones(n_runs, device=dev)
acc_fp32 = torch.ones(n_runs, device=dev)
for _ in range(steps):
    acc_rtn = to_bf16_rtn(acc_rtn + inc)
    acc_sr = to_bf16_sr(acc_sr + inc, gen)
    acc_fp32 = acc_fp32 + inc
exact = 1.0 + steps * inc
rows = [
    {"accumulator": "FP32 (reference)", "mean result": f"{acc_fp32.mean().item():.4f}", "std over runs": f"{acc_fp32.std().item():.4f}"},
    {"accumulator": "BF16, round-to-nearest", "mean result": f"{acc_rtn.mean().item():.4f}", "std over runs": f"{acc_rtn.std().item():.4f}"},
    {"accumulator": "BF16, stochastic rounding", "mean result": f"{acc_sr.mean().item():.4f}", "std over runs": f"{acc_sr.std().item():.4f}"},
]
table(rows, f"(c) Start at 1.0, add {inc} ten thousand times (exact answer {exact:.1f}), {n_runs} runs")

(OUT / "04_probability.md").write_text("\n".join(report))
print(f"\nsaved {OUT / '04_probability.md'}")
