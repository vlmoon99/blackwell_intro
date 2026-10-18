"""Lesson 06 · Chapter 08: Quantization math. The Δ²/12 noise model, group size, clipping,
INT4 vs FP4 grids, and GPTQ-style error compensation vs plain rounding.

    uv run -q lessons/06-math-toolkit/08_quantization_math.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import torch
from tabulate import tabulate

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from common.formats import fp4_decode, mx_quantize, nvfp4_dequantize, nvfp4_quantize, unpack_fp4  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results" / "08_quantization_math"
dev = "cuda"
torch.manual_seed(0)
sections: list[str] = []
data: dict = {}


def table(title: str, rows: list[dict]) -> None:
    md = tabulate(rows, headers="keys", tablefmt="github", disable_numparse=True)
    print(f"\n{title}\n{md}")
    sections.append(f"### {title}\n\n{md}\n")
    data[title] = rows


def rel_err(x: torch.Tensor, xq: torch.Tensor) -> float:
    return ((x - xq).norm() / x.norm()).item()


def heavy_tailed(*shape) -> torch.Tensor:
    """Student-t with 4 degrees of freedom: bell-shaped like real weights, but with outliers."""
    return torch.distributions.StudentT(4.0).sample(shape).to(dev)


def int_quant(x: torch.Tensor, bits: int, group: int | None = None, clip: float = 1.0) -> torch.Tensor:
    """Symmetric absmax integer quantization along the last dim, one scale per `group` values
    (None = one scale for the whole tensor). Returns the dequantized tensor."""
    qmax = 2 ** (bits - 1) - 1
    shp = x.shape
    g = x.reshape(-1, group) if group else x.reshape(1, -1)
    s = (g.abs().amax(-1, keepdim=True) * clip / qmax).clamp(min=1e-12)
    q = torch.clamp(torch.round(g / s), -qmax, qmax)
    return (q * s).reshape(shp)


# ---------------------------------------------------------------- (a) the Δ²/12 noise model
rows = []
for dist, x in [("uniform U(−1,1)", torch.rand(4_000_000, device=dev) * 2 - 1),
                ("normal N(0,1)", torch.randn(4_000_000, device=dev))]:
    for bits in (8, 4):
        qmax = 2 ** (bits - 1) - 1
        delta = x.abs().max().item() / qmax
        xq = int_quant(x, bits)
        mse = ((x - xq) ** 2).mean().item()
        snr = 10 * math.log10((x ** 2).mean().item() / mse)
        rows.append({"data": dist, "bits": str(bits), "step Δ": f"{delta:.4f}",
                     "predicted MSE Δ²/12": f"{delta ** 2 / 12:.3e}", "measured MSE": f"{mse:.3e}",
                     "measured/predicted": f"{mse / (delta ** 2 / 12):.2f}", "SNR dB": f"{snr:.1f}"})
table("(a) Rounding noise: measured MSE vs Δ²/12 (per-tensor absmax)", rows)

# ---------------------------------------------------------------- (b) group size sweep
W = heavy_tailed(4096, 4096)
rows = []
for name, group in [("per-tensor", None), ("per-channel (4096)", 4096), ("group 128", 128),
                    ("group 64", 64), ("group 32", 32), ("group 16", 16)]:
    bpw = 4 + (16 / group if group else 0.0)
    rows.append({"INT4 granularity (FP16 scale)": name, "bits / weight": f"{bpw:.3f}",
                 "relative error": f"{rel_err(W, int_quant(W, 4, group)):.4f}"})
table("(b) INT4 on heavy-tailed weights (Student-t, ν=4, 4096×4096): smaller groups, less error", rows)

# ---------------------------------------------------------------- (c) clipping sweep
rows = []
best = {}
for dist, x in [("normal", torch.randn(4096, 4096, device=dev)), ("heavy-tailed", W)]:
    base = ((x - int_quant(x, 4, 4096)) ** 2).mean().item()
    for clip in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        mse = ((x - int_quant(x, 4, 4096, clip)) ** 2).mean().item()
        rows.append({"data": dist, "clip ratio": f"{clip:.1f}", "MSE vs no clipping": f"{mse / base:.3f}"})
        if mse < best.get(dist, (9e9, 0))[0]:
            best[dist] = (mse, clip)
table("(c) Clipping: INT4 per-channel, MSE relative to plain absmax (lower is better)", rows)
data["(c) best clip"] = {k: v[1] for k, v in best.items()}
print("best clip ratio:", data["(c) best clip"])

# ---------------------------------------------------------------- (d) INT4 vs FP4 grids


def int4_nv_style(x: torch.Tensor) -> torch.Tensor:
    """INT4 with exactly NVFP4's scaling: blocks of 16, FP8 E4M3 block scale, FP32 global scale.
    Same 4.5 bits/weight, only the grid differs (uniform ±7 instead of FP4's ±{0,.5,1,1.5,2,3,4,6})."""
    R, C = x.shape
    gs = x.abs().max() / (7 * 448)
    b = x.view(R, C // 16, 16)
    bs = (b.abs().amax(-1) / 7 / gs).clamp(max=448).to(torch.float8_e4m3fn).float()
    s = (bs * gs).clamp(min=1e-30).unsqueeze(-1)
    return (torch.clamp(torch.round(b / s), -7, 7) * s).view(R, C)


def mxfp4_roundtrip(x: torch.Tensor) -> torch.Tensor:
    q, sc = mx_quantize(x, "fp4")
    vals = fp4_decode(unpack_fp4(q))
    R, C = vals.shape
    return (vals.view(R, C // 32, 32) * sc.float().unsqueeze(-1)).view(R, C)


rows = []
for dist, x in [("uniform", torch.rand(4096, 4096, device=dev) * 2 - 1),
                ("normal", torch.randn(4096, 4096, device=dev)),
                ("heavy-tailed (t, ν=4)", W)]:
    rows.append({"data": dist,
                 "INT4 g16 + FP8 scale (4.5 b)": f"{rel_err(x, int4_nv_style(x)):.4f}",
                 "NVFP4 (4.5 b)": f"{rel_err(x, nvfp4_dequantize(*nvfp4_quantize(x))):.4f}",
                 "MXFP4 (4.25 b)": f"{rel_err(x, mxfp4_roundtrip(x)):.4f}",
                 "INT4 per-channel (4 b)": f"{rel_err(x, int_quant(x, 4, 4096)):.4f}"})
table("(d) Relative error: integer vs float 4-bit grids", rows)

# ---------------------------------------------------------------- (e) GPTQ-lite vs round-to-nearest
torch.manual_seed(1)
d_in, d_out, n_cal = 512, 512, 2048
# correlated calibration inputs: a random mixing of independent features, plus a few loud channels
mix = torch.randn(d_in, d_in, device=dev) / math.sqrt(d_in)
loud = torch.ones(d_in, device=dev)
loud[torch.randperm(d_in, device=dev)[:16]] = 10.0


def make_x(n: int) -> torch.Tensor:
    return (mix @ torch.randn(d_in, n, device=dev) + 0.3 * torch.randn(d_in, n, device=dev)) * loud[:, None]


X_cal, X_test = make_x(n_cal), make_x(n_cal)
Wl = torch.randn(d_out, d_in, device=dev) / math.sqrt(d_in)


def quant_cols(w: torch.Tensor, s: torch.Tensor, qmax: int) -> torch.Tensor:
    return torch.clamp(torch.round(w / s), -qmax, qmax) * s


def gptq(W: torch.Tensor, X: torch.Tensor, bits: int, group: int = 128, damp: float = 0.01) -> torch.Tensor:
    """Quantize the input columns one at a time; push each column's rounding error onto
    the columns not yet quantized, weighted by the inverse Hessian H = X Xᵀ (Frantar et al. 2022)."""
    qmax = 2 ** (bits - 1) - 1
    W = W.clone().double()
    H = (X.double() @ X.double().T)
    H += damp * H.diag().mean() * torch.eye(H.shape[0], device=dev, dtype=H.dtype)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i in range(W.shape[1]):
        if i % group == 0:  # scales for the next group, from the already-updated weights
            s = (W[:, i:i + group].abs().amax(1) / qmax).clamp(min=1e-12)
        q = quant_cols(W[:, i], s, qmax)
        Q[:, i] = q
        err = (W[:, i] - q) / U[i, i]
        W[:, i + 1:] -= err[:, None] * U[i, i + 1:][None, :]
    return Q.float()


def gptq_act_order(W: torch.Tensor, X: torch.Tensor, bits: int) -> torch.Tensor:
    """GPTQ's 'act-order' option: quantize the loudest input channels first, while there are
    still many columns left to absorb their error."""
    perm = torch.argsort((X ** 2).sum(1), descending=True)
    return gptq(W[:, perm], X[perm], bits)[:, torch.argsort(perm)]


def rtn(W: torch.Tensor, bits: int, group: int = 128) -> torch.Tensor:
    return int_quant(W, bits, group)


def out_err(Wq: torch.Tensor, X: torch.Tensor) -> float:
    return ((Wl @ X - Wq @ X).norm() / (Wl @ X).norm()).item()


rows = []
for bits in (4, 3):
    w_rtn, w_gptq, w_ao = rtn(Wl, bits), gptq(Wl, X_cal, bits), gptq_act_order(Wl, X_cal, bits)
    rows.append({"bits (group 128)": str(bits),
                 "weight error RTN": f"{rel_err(Wl, w_rtn):.4f}", "weight error GPTQ": f"{rel_err(Wl, w_gptq):.4f}",
                 "output error RTN ‖WX−ŴX‖/‖WX‖": f"{out_err(w_rtn, X_test):.4f}",
                 "output error GPTQ": f"{out_err(w_gptq, X_test):.4f}",
                 "output error GPTQ act-order": f"{out_err(w_ao, X_test):.4f}",
                 "best gain vs RTN": f"{out_err(w_rtn, X_test) / out_err(w_ao, X_test):.2f}×"})
table("(e) GPTQ-lite vs round-to-nearest on a 512×512 layer (held-out inputs)", rows)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.with_suffix(".md").write_text("\n".join(sections))
OUT.with_suffix(".json").write_text(json.dumps(data, indent=2))
print(f"\nsaved {OUT.with_suffix('.md')}")
