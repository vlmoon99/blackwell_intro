"""Lesson 20 · Step 1: measure before you choose. Fake-quantize Qwen3-8B's weights in BF16 and measure the
exact KL divergence to the original over the whole vocabulary (lesson 19 had to use the top 100).

    uv run -q --with transformers --with safetensors lessons/20-own-recipe/sensitivity.py     # ~15 min

Experiments (weights only; activations stay BF16 here, vLLM adds them back in step 3):
  A  each of the 252 linears alone in NVFP4, the rest BF16   -> which layers hurt?
  B  the whole model in one format (FP8, NVFP4, MXFP4, INT4 g128) and NVFP4 with 3 ways to pick scales
  C  mixed precision: the most sensitive layers in FP8, the rest NVFP4, for growing FP8 budgets
Every B/C number is measured on two disjoint token sets: "select" (used to rank layers) and "check" (never used
for choosing). If they agree, the choice isn't overfitted.
Writes results/ tables + plots and results/fp8_groups.json, the layer list step 2 turns into a real checkpoint.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402
from common.formats import FP4_MAX, FP8_E4M3_MAX, fp4_decode, fp4_encode, mx_quantize, unpack_fp4  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
DATA = ROOT / "models/eval_cache/data/wikitext2_test.json"   # from lesson 19's prepare_data.py
MODEL = "Qwen/Qwen3-8B"
N_SEQ, SEQ_LEN, BATCH = 8, 512, 4
# Lesson 19 measures on the first 128 x 1024 tokens of wikitext-2 test. We choose on tokens after that.
OFFSETS = {"select": 140_000, "check": 200_000}
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
BITS = {"BF16": 16, "FP8": 8.0, "NVFP4": 4.5, "MXFP4": 4.25, "INT4 g128": 4.125}
dev = "cuda"
torch.manual_seed(0)


# ------------------------------------------------------------------ fake quantizers: weight in, BF16 weight out
def fp8_channel(w):
    """FP8 E4M3, one scale per output row (what llm-compressor's FP8_DYNAMIC stores)."""
    s = w.float().abs().amax(1, keepdim=True).clamp(min=1e-12) / FP8_E4M3_MAX
    return ((w.float() / s).to(torch.float8_e4m3fn).float() * s).to(w.dtype)


def fp4_round(x):
    return fp4_decode(fp4_encode(x.clamp(-FP4_MAX, FP4_MAX))).to(x.dtype)


def nvfp4(w, alphas=(1.0,), imp=None):
    """NVFP4 with a per-block scale search. alpha = 1 is plain round-to-nearest with scale = amax / 6
    (lesson 15). alpha < 1 shrinks the scale: the block's largest values clip, everything else gets finer steps.
    Each block keeps the alpha with the smallest error, weighted by imp (mean x^2 per input channel) if given."""
    R, C = w.shape
    x = w.float().view(R, C // 16, 16)
    g = w.float().abs().max().clamp(min=1e-12) / (FP4_MAX * FP8_E4M3_MAX)      # global scale
    amax = x.abs().amax(-1, keepdim=True)
    wt = torch.ones_like(x) if imp is None else imp.float().view(1, C // 16, 16).expand_as(x)
    best, best_err = None, None
    for a in alphas:
        bs = (amax * a / FP4_MAX / g).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()   # FP8 block scale
        s = (bs * g).clamp(min=1e-30)
        q = fp4_round(x / s) * s
        err = ((q - x) ** 2 * wt).sum(-1, keepdim=True)
        if best is None:
            best, best_err = q, err
        else:
            take = err < best_err
            best, best_err = torch.where(take, q, best), torch.where(take, err, best_err)
    return best.view(R, C).to(w.dtype)


def mxfp4(w):
    q, s = mx_quantize(w, "fp4")
    R, C = w.shape
    vals = fp4_decode(unpack_fp4(q.view(torch.uint8))).float().view(R, C // 32, 32)
    return (vals * s.float().unsqueeze(-1)).view(R, C).to(w.dtype)


def int4_g128(w):
    """Symmetric INT4, one scale per 128 weights, round to nearest (llm-compressor's W4A16 without GPTQ)."""
    R, C = w.shape
    x = w.float().view(R, C // 128, 128)
    s = (x.abs().amax(-1, keepdim=True) / 7.5).clamp(min=1e-12)
    return ((x / s).round().clamp(-8, 7) * s).view(R, C).to(w.dtype)


ALPHAS = tuple(np.round(np.linspace(0.70, 1.0, 13), 3))
FORMATS = {
    "FP8": fp8_channel,
    "NVFP4": nvfp4,
    "NVFP4 + MSE scale search": lambda w, imp=None: nvfp4(w, ALPHAS),
    "NVFP4 + importance-weighted search": lambda w, imp=None: nvfp4(w, ALPHAS, imp),
    "MXFP4": mxfp4,
    "INT4 g128": int4_g128,
}
FMT_BITS = {"FP8": 8.0, "MXFP4": 4.25, "INT4 g128": 4.125}


# ------------------------------------------------------------------ model, tokens, reference
def token_sets(tok):
    text = "".join(json.loads(DATA.read_text()))
    ids = tok(text, add_special_tokens=False)["input_ids"]
    out = {}
    for name, off in OFFSETS.items():
        need = off + N_SEQ * SEQ_LEN
        assert len(ids) >= need, f"wikitext has {len(ids)} tokens, need {need}"
        out[name] = torch.tensor(ids[off:need], device=dev).view(N_SEQ, SEQ_LEN)
    return out


@torch.no_grad()
def logprobs(model, ids):
    """log-softmax over the full vocabulary for every position, kept in BF16 (8 x 512 x 152k = 1.2 GB)."""
    return torch.cat([F.log_softmax(model(ids[i:i + BATCH]).logits.float(), -1).to(torch.bfloat16)
                      for i in range(0, len(ids), BATCH)])


@torch.no_grad()
def kl(model, ids, ref):
    """Exact mean KL(P_bf16 || Q) per position, in nats."""
    tot = 0.0
    for i in range(0, len(ids), BATCH):
        lq = F.log_softmax(model(ids[i:i + BATCH]).logits.float(), -1)
        lp = ref[i:i + BATCH].float()
        tot += (lp.exp() * (lp - lq)).sum(-1).sum().item()
    return tot / (len(ids) * ids.shape[1])


def main():
    t_start = time.time()
    RES.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval()
    sets = token_sets(tok)
    linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}
    assert len(linears) == 252
    orig = {n: m.weight.data.clone() for n, m in linears.items()}
    params = {n: w.numel() for n, w in orig.items()}

    # importance = mean x^2 of every input channel, collected on the "select" tokens (an "imatrix")
    imp = {n: torch.zeros(m.in_features, device=dev) for n, m in linears.items()}
    def collect(n):
        def hook(mod, args):   # must return None: a pre-hook's return value would replace the layer's input
            imp[n].add_(args[0].float().pow(2).sum((0, 1)))
        return hook
    hooks = [m.register_forward_pre_hook(collect(n)) for n, m in linears.items()]
    refs = {k: logprobs(model, v) for k, v in sets.items()}
    for h in hooks:
        h.remove()
    print(f"reference done ({time.time() - t_start:.0f}s)", flush=True)

    def apply(assign):
        """assign: name -> format name (missing = BF16)."""
        for n, m in linears.items():
            f = assign.get(n)
            m.weight.data.copy_(orig[n] if f is None else FORMATS[f](orig[n], imp=imp[n]) if "importance" in f
                                else FORMATS[f](orig[n]))

    def bytes_gb(assign):
        return sum(params[n] * (BITS["NVFP4"] if assign.get(n, "BF16").startswith("NVFP4") else
                                FMT_BITS.get(assign.get(n), 16)) / 8 for n in linears) / 1e9

    # ---------------------------------------------------------- A: one linear at a time
    sens = {}
    for i, n in enumerate(linears):
        m = linears[n]
        m.weight.data.copy_(nvfp4(orig[n]))
        sens[n] = kl(model, sets["select"], refs["select"])
        m.weight.data.copy_(orig[n])
        if i % 28 == 0:
            print(f"A {i:3d}/252 {n}: KL {sens[n]:.5f} ({time.time() - t_start:.0f}s)", flush=True)
    grid = np.array([[sens[f"model.layers.{L}.{'self_attn' if t in TYPES[:4] else 'mlp'}.{t}"] for t in TYPES]
                     for L in range(36)])
    (RES / "sensitivity.json").write_text(json.dumps({"layers": list(range(36)), "types": TYPES,
                                                      "kl": grid.tolist(), "params": params}, indent=1))
    top = sorted(sens, key=sens.get, reverse=True)
    save_table([{"rank": r + 1, "layer": n.replace("model.layers.", "L").replace("self_attn.", "").replace("mlp.", ""),
                 "KL alone in NVFP4": sens[n], "M params": params[n] / 1e6,
                 "share of all 252": sens[n] / sum(sens.values())} for r, n in enumerate(top[:15])],
               RES / "most_sensitive", "The 15 linears that hurt most when quantized alone (NVFP4, rest BF16)", floatfmt=".4f")
    per_type = [{"type": t, "sum of KL over 36 layers": grid[:, j].sum(), "share": grid[:, j].sum() / grid.sum(),
                 "share of parameters": sum(params[n] for n in linears if n.endswith(t)) / sum(params.values())}
                for j, t in enumerate(TYPES)]
    save_table(per_type, RES / "per_type", "Sensitivity by layer type (sum of single-layer KLs)", floatfmt=".4f")

    fig, ax = plt.subplots(figsize=(6, 9))
    im = ax.imshow(np.log10(grid), aspect="auto", cmap="magma")
    ax.set_xticks(range(7), [t.replace("_proj", "") for t in TYPES])
    ax.set_ylabel("layer")
    ax.set_title("KL vs BF16 when ONE linear is NVFP4\n(log10, brighter = more sensitive)")
    fig.colorbar(im, ax=ax, label="log10 KL (nats)")
    plt.tight_layout()
    plt.savefig(RES / "sensitivity.png", dpi=120)
    plt.close(fig)

    # ---------------------------------------------------------- B: one format everywhere
    rows = []
    for f in FORMATS:
        assign = {n: f for n in linears}
        apply(assign)
        rows.append({"format (all 252 linears)": f, "linear weights GB": bytes_gb(assign),
                     "KL select": kl(model, sets["select"], refs["select"]),
                     "KL check": kl(model, sets["check"], refs["check"])})
        print(rows[-1], flush=True)
    apply({})
    allfp4 = next(r for r in rows if r["format (all 252 linears)"] == "NVFP4")["KL select"]
    rows.append({"format (all 252 linears)": "sum of the 252 single-layer KLs (A)", "linear weights GB": None,
                 "KL select": sum(sens.values()), "KL check": None})
    save_table(rows, RES / "uniform", f"One format everywhere (weights only, exact KL, {N_SEQ}x{SEQ_LEN} tokens per set)", floatfmt=".4f")

    # ---------------------------------------------------------- C: mixed precision
    # vLLM fuses q,k,v into one matmul and gate,up into another, so those must share a format. The unit we choose
    # is a fused group: qkv, o, gate_up or down of one layer (4 x 36 = 144 units).
    # Moving a unit from NVFP4 to FP8 removes most of its damage (~ the sum of its members' single-layer KL)
    # and costs its params x 3.5 bits. So rank by damage per parameter and spend the FP8 budget from the top.
    base = "NVFP4 + MSE scale search"
    units = {}
    for n in linears:
        L, t = n.split(".")[2], n.split(".")[-1]
        g = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "gate_proj": "gate_up", "up_proj": "gate_up"}.get(t, t[:-5])
        units.setdefault(f"L{L}.{g}", []).append(n)
    u_sens = {u: sum(sens[n] for n in ms) for u, ms in units.items()}
    u_par = {u: sum(params[n] for n in ms) for u, ms in units.items()}
    total = sum(params.values())

    def pick(order, frac):
        chosen, used = [], 0
        for u in order:
            if used + u_par[u] <= frac * total + 1:
                chosen.append(u)
                used += u_par[u]
        return chosen

    def measure(chosen, label, both=True):
        fp8 = {n for u in chosen for n in units[u]}
        assign = {n: ("FP8" if n in fp8 else base) for n in linears}
        apply(assign)
        gb = bytes_gb(assign)
        r = {"FP8 budget (share of params)": label, "groups in FP8": len(chosen), "linear weights GB": gb,
             "bits per weight": gb * 8e9 / total,
             "KL select": kl(model, sets["select"], refs["select"]) if both else None,
             "KL check": kl(model, sets["check"], refs["check"])}
        print(r, flush=True)
        return r

    order = sorted(units, key=lambda u: u_sens[u] / u_par[u], reverse=True)
    mixed, curve, rand_curve = [], [], []
    for frac in (0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 1.0):
        chosen = pick(order, frac)
        mixed.append(measure(chosen, frac))
        curve.append((mixed[-1]["linear weights GB"], mixed[-1]["KL check"]))
        if frac == 0.10:
            (RES / "fp8_groups.json").write_text(json.dumps(
                {"budget": frac, "groups": chosen, "linears": [n for u in chosen for n in units[u]]}, indent=1))
    # the same budgets, but groups picked at random: does the ranking matter?
    rng = np.random.default_rng(0)
    for frac in (0.05, 0.10, 0.20):
        mixed.append(measure(pick(list(rng.permutation(list(units))), frac), f"{frac} (random groups)", both=False))
        rand_curve.append((mixed[-1]["linear weights GB"], mixed[-1]["KL check"]))
    apply({})
    save_table(mixed, RES / "mixed", f"Most sensitive layers in FP8, the rest {base}", floatfmt=".4f")

    plot_pareto()
    print(f"all-NVFP4 KL {allfp4:.4f} vs sum of single-layer KLs {sum(sens.values()):.4f}; "
          f"total {time.time() - t_start:.0f}s")


def plot_pareto():
    """Quality per byte, redrawn from the saved tables (uv run ... sensitivity.py --plot-only)."""
    uni = json.loads((RES / "uniform.json").read_text())
    mix = json.loads((RES / "mixed.json").read_text())
    ranked = [(r["linear weights GB"], r["KL check"]) for r in mix if not isinstance(r["FP8 budget (share of params)"], str)]
    rand = [(r["linear weights GB"], r["KL check"]) for r in mix if isinstance(r["FP8 budget (share of params)"], str)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(*zip(*ranked), "o-", label="most sensitive groups in FP8, rest NVFP4 (ranked by experiment A)")
    ax.plot(*zip(*rand), "x--", color="gray", label="same FP8 budgets, random groups")
    offsets = {"FP8": (6, 4), "NVFP4": (6, 6), "MXFP4": (6, -12), "INT4 g128": (-20, 8),
               "NVFP4 + importance-weighted search": (8, -14)}
    for r in uni:
        f = r["format (all 252 linears)"]
        if f in offsets:
            ax.plot(r["linear weights GB"], r["KL check"], "*" if "importance" in f else "s", ms=12 if "importance" in f else 8)
            ax.annotate(f.replace(" search", ""), (r["linear weights GB"], r["KL check"]),
                        textcoords="offset points", xytext=offsets[f], fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("linear-layer weights (GB)")
    ax.set_ylabel("KL vs BF16 on held-out tokens (nats, log)")
    ax.set_title("Qwen3-8B: quality per byte (weights only, lower-left is better)")
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(RES / "pareto.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    plot_pareto() if "--plot-only" in sys.argv else main()
