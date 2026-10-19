"""Lesson 20 · E: where does each checkpoint put its rounding error?

A layer's output error is roughly sum over input channels j of E[x_j^2] * sum_i (W - Wq)_ij^2. So we weight
each column's squared error by E[x^2] of that input channel (measured on the calibration-like token set) and
compare it with the plain, unweighted error, per layer, for two stored checkpoints.

    uv run -q --with transformers --with safetensors lessons/20-own-recipe/weighted_error.py \
        models/qwen3-8b-nvfp4a16 models/qwen3-8b-own-imatrix-a16
"""
from __future__ import annotations

import sys

import torch
from safetensors import safe_open

from check_checkpoint import dequant
from sensitivity import MODEL, RES, ROOT, dev, token_sets, AutoModelForCausalLM, AutoTokenizer, save_table  # noqa: F401


def main(dirs):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval()
    linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}
    imp = {n: torch.zeros(m.in_features, device=dev) for n, m in linears.items()}
    cnt = {"n": 0}

    def collect(n):
        def hook(mod, args):
            imp[n].add_(args[0].float().pow(2).reshape(-1, args[0].shape[-1]).sum(0))
        return hook
    hs = [m.register_forward_pre_hook(collect(n)) for n, m in linears.items()]
    with torch.no_grad():
        for ids in token_sets(tok)["select"]:
            model(ids.to(dev).unsqueeze(0) if ids.dim() == 1 else ids.to(dev))
    for h in hs:
        h.remove()

    per_layer = {}
    for d in dirs:
        with safe_open(str(ROOT / d / "model.safetensors"), "pt") as f:
            for n, m in linears.items():
                w = m.weight.data.float()
                e2 = (dequant(f, n).float() - w).pow(2)              # (out, in)
                i = imp[n] / imp[n].mean()
                plain = (e2.sum() / w.pow(2).sum()).item()
                weighted = ((e2 * i).sum() / (w.pow(2) * i).sum()).item()
                per_layer.setdefault(n, {})[d] = (plain, weighted)

    rows = []
    for d in dirs:
        p = [v[d][0] for v in per_layer.values()]
        q = [v[d][1] for v in per_layer.values()]
        rows.append({"checkpoint": d, "plain rel. error (mean)": sum(p) / len(p),
                     "E[x²]-weighted rel. error (mean)": sum(q) / len(q), "weighted (max)": max(q),
                     "layer with max": max(per_layer, key=lambda n: per_layer[n][d][1])})
    save_table(rows, RES / "weighted_error", "Rounding error per layer, plain vs weighted by E[x^2] of the inputs",
               floatfmt=".4f")
    a, b = dirs[0], dirs[-1]
    worst = sorted(per_layer, key=lambda n: per_layer[n][b][1] / per_layer[n][a][1], reverse=True)[:12]
    save_table([{"layer": n, f"{a} plain": per_layer[n][a][0], f"{b} plain": per_layer[n][b][0],
                 f"{a} weighted": per_layer[n][a][1], f"{b} weighted": per_layer[n][b][1]} for n in worst],
               RES / "weighted_error_worst", f"Layers where {b} is worst relative to {a}", floatfmt=".4f")


if __name__ == "__main__":
    main(sys.argv[1:])
