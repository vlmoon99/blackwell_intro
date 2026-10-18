"""Lesson 20: is a compressed-tensors NVFP4 checkpoint right, independent of any engine?

Loads the BF16 model, replaces every quantized linear's weight with *our own* dequantization of the stored
FP4 values + FP8 block scales + global scale (lesson 15's format), and measures the exact KL to BF16 on the
same token sets as sensitivity.py (weights only: activations stay BF16).

    uv run -q --with transformers --with safetensors lessons/20-own-recipe/check_checkpoint.py \
        models/qwen3-8b-nvfp4a16 models/qwen3-8b-own-imatrix-a16
"""
from __future__ import annotations

import pathlib
import sys

import torch
from safetensors import safe_open

from sensitivity import (MODEL, RES, ROOT, dev, kl, logprobs, token_sets,  # noqa: F401
                         AutoModelForCausalLM, AutoTokenizer, save_table)
from common.formats import fp4_decode, unpack_fp4


def dequant(f, name):
    v = fp4_decode(unpack_fp4(f.get_tensor(name + ".weight_packed").to(dev).view(torch.uint8))).float()
    R, C = v.shape
    s = f.get_tensor(name + ".weight_scale").to(dev).float()
    g = f.get_tensor(name + ".weight_global_scale").to(dev).float()       # llm-compressor stores the multiplier
    return (v.view(R, C // 16, 16) * s.unsqueeze(-1) / g).view(R, C).to(torch.bfloat16)


def main(dirs):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval()
    sets = token_sets(tok)
    refs = {k: logprobs(model, v) for k, v in sets.items()}
    linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}
    orig = {n: m.weight.data.clone() for n, m in linears.items()}
    rows = []
    for d in dirs:
        p = ROOT / d
        with safe_open(str(p / "model.safetensors"), "pt") as f:
            for n, m in linears.items():
                m.weight.data.copy_(dequant(f, n))
        rows.append({"checkpoint": d, "KL select": kl(model, sets["select"], refs["select"]),
                     "KL check": kl(model, sets["check"], refs["check"])})
        print(rows[-1], flush=True)
        for n, m in linears.items():
            m.weight.data.copy_(orig[n])
    save_table(rows, RES / "checkpoint_check", "Stored NVFP4 weights, dequantized by us, exact KL vs BF16 (weights only)",
               floatfmt=".4f")


if __name__ == "__main__":
    main(sys.argv[1:])
