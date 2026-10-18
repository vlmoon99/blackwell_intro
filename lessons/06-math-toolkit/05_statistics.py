"""Lesson 06 · Chapter 05: Statistics.

  (a) time one 4096^3 BF16 matmul 200 times, one by one: mean / median / p99 / std / 95% CI, warmup outliers
  (b) how wide is the 95% confidence interval of an eval score with n questions? (formula + bootstrap)
  (c) kurtosis of a normal vs a heavy-tailed tensor, and how the same quantizer scores on each by different error metrics
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from tabulate import tabulate

from common.formats import nvfp4_quantize, nvfp4_dequantize

OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
dev = "cuda"
torch.manual_seed(0)
report = []


def table(rows, title, note=""):
    md = tabulate(rows, headers="keys", tablefmt="github")
    print(f"\n{title}\n{md}")
    report.append(f"### {title}\n\n{md}\n" + (f"\n{note}\n" if note else ""))


# ---------------------------------------------------------------- (a) timing statistics
N = 4096
a = torch.randn(N, N, device=dev, dtype=torch.bfloat16)
b = torch.randn(N, N, device=dev, dtype=torch.bfloat16)
torch.cuda.synchronize()
times = []
for i in range(200):  # NO warmup on purpose: the first calls are part of the lesson
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    a @ b
    e.record()
    torch.cuda.synchronize()
    times.append(s.elapsed_time(e))  # ms
t = np.array(times)
flops = 2 * N ** 3


def stats(x):
    m, sd = x.mean(), x.std(ddof=1)
    se = sd / math.sqrt(len(x))
    return {"n": len(x), "mean ms": f"{m:.3f}", "median ms": f"{np.median(x):.3f}",
            "p1 ms": f"{np.percentile(x, 1):.3f}", "p99 ms": f"{np.percentile(x, 99):.3f}", "max ms": f"{x.max():.3f}",
            "std ms": f"{sd:.3f}", "95% CI of mean": f"±{1.96 * se:.3f}",
            "TFLOPS @ median": f"{flops / (np.median(x) / 1e3) / 1e12:.1f}"}


rows = [{"samples": "all 200 (incl. first calls)", **stats(t)},
        {"samples": "after dropping first 10", **stats(t[10:])}]
table(rows, f"(a) One {N}³ BF16 matmul timed 200 times individually (CUDA events)",
      "First 5 calls (ms): " + ", ".join(f"{v:.2f}" for v in t[:5]))

# ---------------------------------------------------------------- (b) eval accuracy CI
p = 0.7
rng = np.random.default_rng(0)
rows = []
for n in [50, 100, 500, 1000, 5000]:
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    # bootstrap: one simulated eval run of n questions, resampled 5000 times
    answers = rng.random(n) < p
    boots = rng.choice(answers, size=(5000, n), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # how much would a *re-run* on a fresh question set move the score?
    reruns = (rng.random((5000, n)) < p).mean(1)
    rows.append({"questions n": n, "formula ±(points)": f"{100 * half:.1f}",
                 "bootstrap ±(points)": f"{100 * (hi - lo) / 2:.1f}",
                 "fresh re-runs: 95% range": f"{100 * np.percentile(reruns, 2.5):.1f} – {100 * np.percentile(reruns, 97.5):.1f}"})
table(rows, "(b) 95% confidence interval of an eval score, true accuracy 70%")

# paired comparison: model B fixes 30 questions A got wrong and breaks 10 that A got right (+4 points)
n = 500
base = rng.random(n) < 0.70
better = base.copy()
better[rng.choice(np.flatnonzero(~base), 30, replace=False)] = True
better[rng.choice(np.flatnonzero(base), 10, replace=False)] = False
d = better.astype(float) - base.astype(float)
unpaired_se = math.sqrt(base.mean() * (1 - base.mean()) / n + better.mean() * (1 - better.mean()) / n)
paired_se = d.std(ddof=1) / math.sqrt(n)
rows = [{"test": "unpaired (treat runs as independent)", "difference (points)": f"{100 * d.mean():+.1f}",
         "95% CI ±(points)": f"{100 * 1.96 * unpaired_se:.1f}", "significant?": "yes" if abs(d.mean()) > 1.96 * unpaired_se else "no"},
        {"test": "paired (same questions, per-question diff)", "difference (points)": f"{100 * d.mean():+.1f}",
         "95% CI ±(points)": f"{100 * 1.96 * paired_se:.1f}", "significant?": "yes" if abs(d.mean()) > 1.96 * paired_se else "no"}]
table(rows, "(b2) Model A vs model B on the same 500 questions")

# ---------------------------------------------------------------- (c) kurtosis + quant error metrics
def moments(x):
    x = x.float().flatten()
    z = (x - x.mean()) / x.std()
    return (z ** 3).mean().item(), (z ** 4).mean().item()


R, C = 4096, 4096
normal = torch.randn(R, C, device=dev)
# heavy tail: Student-t with 3 degrees of freedom, scaled to the same std
df = 3.0
student = torch.distributions.StudentT(df).sample((R, C)).to(dev)
student = student / student.std()
# "outlier channels": normal weights where 1% of columns are 20x larger (what LLM activations look like)
outlier = normal.clone()
cols = torch.randperm(C, device=dev)[: C // 100]
outlier[:, cols] *= 20
outlier = outlier / outlier.std()


def int4_per_tensor_snr(x):
    scale = x.abs().max() / 7  # symmetric INT4: integers -7..7, ONE scale for the whole tensor
    err = (x / scale).round().clamp(-7, 7) * scale - x
    return f"{(10 * torch.log10(x.pow(2).mean() / err.pow(2).mean())).item():.1f}"


def metrics(x):
    xq = nvfp4_dequantize(*nvfp4_quantize(x))
    err = xq - x
    mse = (err ** 2).mean()
    return {"MSE": f"{mse.item():.4f}", "RMSE / RMS(x)": f"{(mse.sqrt() / x.pow(2).mean().sqrt()).item():.3f}",
            "SNR dB": f"{(10 * torch.log10(x.pow(2).mean() / mse)).item():.1f}",
            "cosine": f"{torch.nn.functional.cosine_similarity(x.flatten(), xq.flatten(), 0).item():.4f}",
            "max abs err": f"{err.abs().max().item():.3f}",
            "median rel. err": f"{(err.abs() / x.abs().clamp_min(1e-6)).median().item():.3f}",
            "SNR dB, INT4 per-tensor": int4_per_tensor_snr(x)}


rows = []
for name, x in [("normal", normal), ("Student-t (ν=3)", student), ("normal + 1% outlier columns ×20", outlier)]:
    sk, ku = moments(x)
    rows.append({"tensor 4096×4096": name, "skew": f"{sk:.2f}", "kurtosis": f"{ku:.1f}", **metrics(x)})
table(rows, "(c) Same NVFP4 quantizer (common/formats.py), three tensors with std 1", "Kurtosis of a normal = 3. All columns except the last are NVFP4 (one scale per 16 values); the last column is plain INT4 with one scale per tensor.")

(OUT / "05_statistics.md").write_text("\n".join(report))
print(f"\nsaved {OUT / '05_statistics.md'}")
