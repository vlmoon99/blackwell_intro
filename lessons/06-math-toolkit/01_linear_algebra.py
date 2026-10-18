"""Lesson 06 · Chapter 01: Linear algebra.
(a) SVD low-rank approximation error vs rank, and LoRA parameter counts.
(b) A Hadamard rotation spreads outlier channels, so NVFP4 quantization hurts less.
(c) Attention written with einsum matches torch's scaled_dot_product_attention."""
import json
import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from tabulate import tabulate

from common.formats import nvfp4_dequantize, nvfp4_quantize

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "01_linear_algebra"
torch.manual_seed(0)
dev = "cuda"
t0 = time.time()
sections, data = [], {}


def table(title, rows, floatfmt=".4g"):
    md = tabulate(rows, headers="keys", tablefmt="github", floatfmt=floatfmt)
    print(f"\n{title}\n{md}")
    sections.append(f"### {title}\n\n{md}\n")
    data[title] = rows


# ---------------------------------------------------------------- (a) SVD / low rank
# Build a 4096x4096 matrix whose singular values decay like a power law (real weight
# matrices look roughly like this), then keep only the top-r singular directions.
n = 4096
U, _ = torch.linalg.qr(torch.randn(n, n, device=dev))
V, _ = torch.linalg.qr(torch.randn(n, n, device=dev))
s_true = (torch.arange(1, n + 1, device=dev).float()) ** -0.8
W = (U * s_true) @ V.T

U_, S, Vh = torch.linalg.svd(W)
total_energy = (S ** 2).sum()
rows = []
for r in [8, 32, 128, 512, 1024, 2048]:
    W_r = (U_[:, :r] * S[:r]) @ Vh[:r]
    rel_err = ((W - W_r).norm() / W.norm()).item()
    energy = ((S[:r] ** 2).sum() / total_energy).item()
    params = 2 * n * r                       # B is [n, r], A is [r, n]
    rows.append({"rank r": r,
                 "energy kept %": 100 * energy,
                 "rel. error ‖W−W_r‖/‖W‖": rel_err,
                 "params (B·A)": params,
                 "% of full W": 100 * params / (n * n)})
table("(a) Low-rank approximation of a 4096×4096 matrix (singular values ∝ i^-0.8)", rows)

# Eckart-Young check: the error equals the energy in the dropped singular values
r = 128
W_r = (U_[:, :r] * S[:r]) @ Vh[:r]
eckart = math.sqrt((S[r:] ** 2).sum().item())
data["eckart_young_check"] = {"rank": r, "measured": (W - W_r).norm().item(), "sqrt(sum dropped s^2)": eckart}
print(f"Eckart-Young check (r={r}): ‖W−W_r‖ = {(W - W_r).norm().item():.6f}, "
      f"√Σ dropped σ² = {eckart:.6f}")

# LoRA sizes for real layer shapes
lora_rows = []
for name, (d_out, d_in) in {"Qwen3-8B q_proj 4096×4096": (4096, 4096),
                            "Qwen3-8B mlp up_proj 12288×4096": (12288, 4096)}.items():
    for r in [8, 16, 64]:
        p = r * (d_in + d_out)
        lora_rows.append({"layer": name, "rank": r, "LoRA params": p,
                          "% of layer": 100 * p / (d_in * d_out)})
table("LoRA adapter size: ΔW = B·A with B [d_out, r], A [r, d_in]", lora_rows)


# ---------------------------------------------------------------- (b) Hadamard rotation
def hadamard(n, device):
    """Sylvester construction, normalised so H·Hᵀ = I (an orthogonal matrix)."""
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)


d_in, d_out, tokens = 4096, 4096, 512
W = torch.randn(d_out, d_in, device=dev) * 0.02
X = torch.randn(tokens, d_in, device=dev)
# LLM activations have a few huge "outlier channels": same input dims, every token.
outlier_ch = torch.randperm(d_in, device=dev)[:8]
X[:, outlier_ch] *= 50.0
H = hadamard(d_in, dev)
print(f"\nH·Hᵀ = I ? max |H·Hᵀ − I| = {(H @ H.T - torch.eye(d_in, device=dev)).abs().max().item():.2e}")

Y_ref = X @ W.T


def q(t):  # NVFP4 round trip along the last (K) dim
    return nvfp4_dequantize(*nvfp4_quantize(t))


def q_int4_row(t):  # symmetric INT4, one scale per row (per token / per output channel)
    scale = t.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 7
    return (t / scale).round().clamp(-8, 7) * scale


def stats(t):
    return t.abs().max().item(), t.pow(2).mean().sqrt().item()


rows = []
for label, Xu, Wu in [("plain", X, W), ("Hadamard-rotated", X @ H, W @ H)]:
    # (X·H)·(W·H)ᵀ = X·H·Hᵀ·Wᵀ = X·Wᵀ : same exact answer, different numbers to quantize
    exact = (Xu @ Wu.T - Y_ref).norm() / Y_ref.norm()
    err_nv = ((q(Xu) @ q(Wu).T - Y_ref).norm() / Y_ref.norm()).item()
    err_i4 = ((q_int4_row(Xu) @ q_int4_row(Wu).T - Y_ref).norm() / Y_ref.norm()).item()
    xmax, xrms = stats(Xu)
    rows.append({"activations X": label,
                 "max |x|": xmax, "rms x": xrms, "max/rms": xmax / xrms,
                 "rotation error (fp32)": exact.item(),
                 "INT4 per-row W·x error %": 100 * err_i4,
                 "NVFP4 W·x error %": 100 * err_nv})
table("(b) 4-bit W·x (W and X both quantized) with 8 outlier input channels ×50", rows)

# ---------------------------------------------------------------- (c) attention via einsum
B_, Hh, Sq, D = 2, 8, 256, 64
Q = torch.randn(B_, Hh, Sq, D, device=dev)
K = torch.randn(B_, Hh, Sq, D, device=dev)
Vv = torch.randn(B_, Hh, Sq, D, device=dev)
scores = torch.einsum("bhqd,bhkd->bhqk", Q, K) / math.sqrt(D)       # Q·Kᵀ/√d
mask = torch.ones(Sq, Sq, device=dev, dtype=torch.bool).tril()      # causal
scores = scores.masked_fill(~mask, float("-inf"))
P = scores.softmax(-1)
O_ein = torch.einsum("bhqk,bhkd->bhqd", P, Vv)                      # P·V
O_sdpa = F.scaled_dot_product_attention(Q, K, Vv, is_causal=True)
diff = (O_ein - O_sdpa).abs().max().item()
attn_flops = 2 * (2 * B_ * Hh * Sq * Sq * D)                        # QKᵀ and PV
table("(c) Causal attention: einsum vs F.scaled_dot_product_attention",
      [{"shape [B,H,S,D]": f"[{B_},{Hh},{Sq},{D}]", "max |diff|": diff,
        "rows of P sum to 1": bool(torch.allclose(P.sum(-1), torch.ones_like(P.sum(-1)))),
        "matmul FLOPs (2 matmuls)": attn_flops}])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.with_suffix(".md").write_text("\n".join(sections))
OUT.with_suffix(".json").write_text(json.dumps(data, indent=2, default=str))
print(f"\nDone in {time.time() - t0:.1f} s. Saved {OUT.with_suffix('.md')}")
