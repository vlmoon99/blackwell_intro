"""Lesson 06 · Chapter 07: Floating point. Formats side by side, accumulation error,
safe / online softmax, and why GPU sums are not bit-reproducible.

    uv run -q lessons/06-math-toolkit/07_floating_point.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import torch
from tabulate import tabulate

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from common.formats import FP4_VALUES  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results" / "07_floating_point"
torch.manual_seed(0)
dev = "cuda"
sections: list[str] = []
data: dict = {}


def table(title: str, rows: list[dict]) -> None:
    md = tabulate(rows, headers="keys", tablefmt="github", disable_numparse=True)
    print(f"\n{title}\n{md}")
    sections.append(f"### {title}\n\n{md}\n")
    data[title] = rows


def g(x: float) -> str:
    return f"{x:.3g}"


# ---------------------------------------------------------------- (a) the format table
def minifloat(e_bits: int, m_bits: int, ieee_inf: bool = False, nan_top_mantissa: bool = False):
    """Max, min normal, min subnormal and epsilon of a small float computed from its bit layout."""
    bias = 2 ** (e_bits - 1) - 1
    e_max = 2**e_bits - 1 - (1 if ieee_inf else 0) - bias  # top exponent reserved for inf/nan in IEEE style
    m_top = (2**m_bits - 1) / 2**m_bits
    if nan_top_mantissa:  # E4M3 'fn': only S.1111.111 is NaN, so the top exponent works except the last code
        m_top = (2**m_bits - 2) / 2**m_bits
    return dict(max=(1 + m_top) * 2.0**e_max, min_normal=2.0 ** (1 - bias),
                min_sub=2.0 ** (1 - bias - m_bits), eps=2.0**-m_bits)


rows = []
uses = {
    "FP32": "master weights, optimizer state, accumulators",
    "TF32": "FP32 matmuls on tensor cores (input rounding only)",
    "FP16": "inference activations; training needs loss scaling",
    "BF16": "default for training + inference (FP32 range)",
    "FP8 E4M3": "weights + activations (more precision)",
    "FP8 E5M2": "gradients (more range)",
    "FP6 E2M3": "MXFP6 weights/activations",
    "FP6 E3M2": "MXFP6, more range",
    "FP4 E2M1": "NVFP4 / MXFP4 elements, only with block scales",
    "E8M0": "MX block scale: power of two only",
}
for name, dt in [("FP32", torch.float32), ("FP16", torch.float16), ("BF16", torch.bfloat16),
                 ("FP8 E4M3", torch.float8_e4m3fn), ("FP8 E5M2", torch.float8_e5m2)]:
    fi = torch.finfo(dt)
    bits = fi.bits
    rows.append({"format": name, "bits": str(bits), "max": g(fi.max), "min normal": g(fi.tiny),
                 "eps (1 ULP at 1.0)": g(fi.eps), "decimal digits": f"{-torch.log10(torch.tensor(fi.eps)).item():.1f}",
                 "typical use": uses[name]})
rows.insert(1, {"format": "TF32", "bits": "19 (in 32)", "max": g(torch.finfo(torch.float32).max),
                "min normal": g(torch.finfo(torch.float32).tiny), "eps (1 ULP at 1.0)": g(2.0**-10),
                "decimal digits": "3.0", "typical use": uses["TF32"]})
for name, e, m in [("FP6 E2M3", 2, 3), ("FP6 E3M2", 3, 2), ("FP4 E2M1", 2, 1)]:
    f = minifloat(e, m)  # OCP MX element formats: no inf/nan, every code is a number
    rows.append({"format": name, "bits": str(1 + e + m), "max": g(f["max"]), "min normal": g(f["min_normal"]),
                 "eps (1 ULP at 1.0)": g(f["eps"]), "decimal digits": f"{-torch.log10(torch.tensor(f['eps'])).item():.1f}",
                 "typical use": uses[name]})
e8 = torch.finfo(torch.float8_e8m0fnu)
rows.append({"format": "E8M0", "bits": "8", "max": g(e8.max), "min normal": g(e8.tiny),
             "eps (1 ULP at 1.0)": "1 (×2 steps)", "decimal digits": "0", "typical use": uses["E8M0"]})
table("(a) Range vs precision of every format", rows)

# every non-negative FP4 E2M1 value, and count FP8 E4M3 values by decoding all 256 bit patterns
fp4 = FP4_VALUES.tolist()
all_e4m3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
finite = all_e4m3[torch.isfinite(all_e4m3)]
nonneg = finite[finite >= 0].unique()
all_e5m2 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e5m2).float()
grid_rows = [
    {"format": "FP4 E2M1", "non-negative values": ", ".join(f"{v:g}" for v in fp4),
     "distinct finite values": str(len(fp4) * 2 - 1)},
    {"format": "FP8 E4M3", "non-negative values": f"{len(nonneg)} values, 0 … {nonneg.max().item():g}",
     "distinct finite values": f"{finite.unique().numel()} (+{256 - torch.isfinite(all_e4m3).sum().item()} NaN codes, no inf)"},
    {"format": "FP8 E5M2", "non-negative values": f"0 … {all_e5m2[torch.isfinite(all_e5m2)].max().item():g}",
     "distinct finite values": f"{all_e5m2[torch.isfinite(all_e5m2)].unique().numel()} "
                               f"(+{torch.isinf(all_e5m2).sum().item()} inf, {torch.isnan(all_e5m2).sum().item()} NaN codes)"},
]
table("(a2) Every value a tiny float can hold", grid_rows)

# rounding: RNE vs stochastic rounding, and saturation vs overflow
x = torch.full((1_000_000,), 1.0 + 2**-9, device=dev)  # halfway-ish below 1 BF16 ULP (2^-7)
rne = x.to(torch.bfloat16).float().mean().item()
# stochastic rounding: add random bits below the BF16 cut-off, then truncate (round up with prob = fraction)
rnd = torch.randint(0, 1 << 16, x.shape, device=dev, dtype=torch.int32)
bits = (x.view(torch.int32) + rnd) & ~0xFFFF                 # truncate FP32 -> BF16 bit pattern
sr = bits.view(torch.float32).mean().item()
big = torch.tensor([500.0, 1e6], device=dev)
round_rows = [
    {"test": "1 + 2^-9 → BF16, round-to-nearest-even (mean of 1M)", "result": f"{rne:.6f}", "exact": f"{1 + 2**-9:.6f}"},
    {"test": "1 + 2^-9 → BF16, stochastic rounding (mean of 1M)", "result": f"{sr:.6f}", "exact": f"{1 + 2**-9:.6f}"},
    {"test": "500 and 1e6 → FP8 E4M3 (PyTorch cast saturates)", "result": str(big.to(torch.float8_e4m3fn).float().tolist()),
     "exact": "max is 448"},
    {"test": "1e6 → FP8 E5M2 (cast)", "result": str(big[1:].to(torch.float8_e5m2).float().tolist()),
     "exact": "max is 57344"},
    {"test": "1e6 → FP16 (cast)", "result": str(torch.tensor(1e6).to(torch.float16).item()), "exact": "max is 65504"},
]
table("(a3) Rounding and overflow", round_rows)

# ---------------------------------------------------------------- (b) summing 1M numbers
N = 1_000_000
v64 = torch.rand(N, dtype=torch.float64, device=dev)   # U(0,1): all positive, the hard case for running sums
exact = v64.sum().item()


def seq_sum(t: torch.Tensor, acc_dtype: torch.dtype, kahan: bool = False, chunks: int = 1000) -> float:
    """Running (sequential) sum, vectorised over `chunks` independent lanes, then lanes added in FP64.
    Each lane does N/chunks sequential additions, like one thread of a GPU reduction."""
    lanes = t.view(chunks, -1).to(acc_dtype)
    s = torch.zeros(chunks, dtype=acc_dtype, device=dev)
    c = torch.zeros_like(s)
    for j in range(lanes.shape[1]):
        if kahan:
            y = lanes[:, j] - c
            tt = s + y
            c = (tt - s) - y
            s = tt
        else:
            s = s + lanes[:, j]
    return s.double().sum().item()


bf = v64.to(torch.bfloat16)
sum_rows = []
cases = [
    ("BF16 running sum, BF16 accumulator", seq_sum(bf, torch.bfloat16)),
    ("BF16 inputs, FP32 accumulator (tensor-core style)", seq_sum(bf, torch.float32)),
    ("FP32 running sum", seq_sum(v64.float(), torch.float32)),
    ("FP32 running sum, Kahan compensated", seq_sum(v64.float(), torch.float32, kahan=True)),
    ("FP32 torch.sum (tree reduction)", v64.float().sum().item()),
    ("FP64 torch.sum (reference)", exact),
]
for name, val in cases:
    ref = exact if "BF16 inputs" not in name and "BF16 running" not in name else bf.double().sum().item()
    sum_rows.append({"method (1M numbers in U(0,1), 1000 lanes × 1000 adds)": name, "sum": f"{val:,.2f}",
                     "relative error": f"{abs(val - ref) / ref:.2e}"})
table("(b) Summing many numbers: accumulator precision matters", sum_rows)

# ---------------------------------------------------------------- (c) softmax
logits = torch.tensor([10.0, 12.0, 15.0], device=dev, dtype=torch.float16)
naive = torch.exp(logits) / torch.exp(logits).sum()
safe = torch.exp(logits - logits.max()) / torch.exp(logits - logits.max()).sum()
ref = torch.softmax(logits.double(), 0)

big_logits = torch.randn(1, 32768, device=dev) * 4
full = torch.softmax(big_logits, -1)
# online softmax: walk over chunks keeping running max m and running denominator l
m = torch.full((1, 1), -float("inf"), device=dev)
l = torch.zeros(1, 1, device=dev)
for chunk in big_logits.split(1024, -1):
    m_new = torch.maximum(m, chunk.max(-1, keepdim=True).values)
    l = l * torch.exp(m - m_new) + torch.exp(chunk - m_new).sum(-1, keepdim=True)
    m = m_new
online = torch.exp(big_logits - m) / l
soft_rows = [
    {"case": "FP16 naive exp(x)/Σexp(x), x = [10, 12, 15]", "result": str([round(v, 4) for v in naive.float().tolist()]),
     "note": f"exp(12) = {torch.exp(torch.tensor(12.0, dtype=torch.float16)).item()} > 65504 → inf/inf = NaN"},
    {"case": "FP16 safe exp(x − max)/Σ", "result": str([round(v, 4) for v in safe.float().tolist()]),
     "note": f"max |err| vs FP64 = {(safe.double() - ref).abs().max().item():.1e}"},
    {"case": "online softmax, 32 chunks of 1024 vs full softmax (FP32)", "result": "",
     "note": f"max |diff| = {(online - full).abs().max().item():.1e}"},
]
table("(c) Softmax: overflow and the online trick", soft_rows)

# ---------------------------------------------------------------- (d) non-associativity
a, b, c = torch.tensor(1e8, dtype=torch.float32), torch.tensor(-1e8, dtype=torch.float32), torch.tensor(1.0, dtype=torch.float32)
y = torch.randn(10_000_000, device=dev)
orders = {
    "torch.sum": y.sum().item(),
    "sum of 1000 chunks": y.view(1000, -1).sum(1).sum().item(),
    "sum of reversed": y.flip(0).sum().item(),
    "sum after random shuffle": y[torch.randperm(y.numel(), device=dev)].sum().item(),
    "FP64 reference": y.double().sum().item(),
}
assoc_rows = [{"expression": "(1e8 + −1e8) + 1", "FP32 result": f"{((a + b) + c).item():g}"},
              {"expression": "1e8 + (−1e8 + 1)", "FP32 result": f"{(a + (b + c)).item():g}"}]
assoc_rows += [{"expression": f"10M randn: {k}", "FP32 result": f"{v:.6f}"} for k, v in orders.items()]
table("(d) Order changes the answer", assoc_rows)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.with_suffix(".md").write_text("\n".join(sections))
OUT.with_suffix(".json").write_text(json.dumps(data, indent=2))
print(f"\nsaved {OUT.with_suffix('.md')}")
