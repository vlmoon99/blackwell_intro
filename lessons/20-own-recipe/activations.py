"""Lesson 20 · Experiment D: how much of W4A4's damage comes from the activations?

Step 1 quantized weights only. The real NVFP4 checkpoints are W4A4: every linear's *input* is also rounded to
NVFP4 (16 values per block, FP8 block scale), on the fly. Same fake-quant setup and exact KL as sensitivity.py:

    uv run -q --with transformers --with safetensors lessons/20-own-recipe/activations.py     # ~5 min
"""
from __future__ import annotations

import json
import sys

import torch

from sensitivity import (ALPHAS, MODEL, RES, dev, kl, logprobs, nvfp4, token_sets,  # noqa: F401
                         AutoModelForCausalLM, AutoTokenizer, save_table)


def act_nvfp4(x: torch.Tensor) -> torch.Tensor:
    """NVFP4 on activations, per token row: blocks of 16 along the hidden dim. The global scale comes from the
    whole tensor here (vLLM uses one calibrated per layer), block scales are computed live, like the kernel does."""
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    return nvfp4(flat).reshape(shape)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval()
    sets = token_sets(tok)
    linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}
    orig = {n: m.weight.data.clone() for n, m in linears.items()}

    imp = {n: torch.zeros(m.in_features, device=dev) for n, m in linears.items()}

    def collect(n):
        def hook(mod, args):
            imp[n].add_(args[0].float().pow(2).sum((0, 1)))
        return hook
    hs = [m.register_forward_pre_hook(collect(n)) for n, m in linears.items()]
    refs = {k: logprobs(model, v) for k, v in sets.items()}
    for h in hs:
        h.remove()

    def quant_inputs(on: bool):
        if not on:
            return []
        return [m.register_forward_pre_hook(lambda mod, args: (act_nvfp4(args[0]),)) for m in linears.values()]

    def set_weights(kind):
        for n, m in linears.items():
            w = orig[n]
            m.weight.data.copy_(w if kind == "BF16" else nvfp4(w) if kind == "NVFP4" else nvfp4(w, ALPHAS, imp[n]))

    rows = []
    for w_kind, a_on in (("BF16", True), ("NVFP4", False), ("NVFP4", True),
                         ("NVFP4 importance-weighted", False), ("NVFP4 importance-weighted", True)):
        set_weights(w_kind)
        hs = quant_inputs(a_on)
        rows.append({"weights": w_kind, "activations": "NVFP4" if a_on else "BF16",
                     "KL select": kl(model, sets["select"], refs["select"]),
                     "KL check": kl(model, sets["check"], refs["check"])})
        for h in hs:
            h.remove()
        print(rows[-1], flush=True)
    set_weights("BF16")
    save_table(rows, RES / "activations", "Weights vs activations: where W4A4's damage comes from (exact KL, fake quant)",
               floatfmt=".4f")


if __name__ == "__main__":
    sys.exit(main())
