"""Lesson 30 · Step 4: fold the LoRA adapter into the base weights: W' = W + (alpha / r) · B·A.
The result is an ordinary BF16 checkpoint (no peft needed to run it), which the lesson 19 harness can evaluate.

    python3 lessons/30-lora-finetune/merge.py --model Qwen/Qwen3-8B --adapter models/lora-banking77-Qwen3-8B
Runs in the bi-ft image (see run.sh). Writes models/qwen3-8b-banking77-merged/ (~16 GB, gitignored).
"""
import argparse
import pathlib

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", default=None)
args = ap.parse_args()
out = ROOT / (args.out or f"models/{args.model.split('/')[-1].lower()}-banking77-merged")

base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, str(ROOT / args.adapter))
# check the algebra on one layer before trusting merge_and_unload
lyr = model.base_model.model.model.layers[0].self_attn.q_proj
x = torch.randn(3, lyr.in_features, dtype=torch.bfloat16)
y_adapter = lyr(x)
W = lyr.base_layer.weight.float() + lyr.scaling["default"] * (lyr.lora_B["default"].weight.float() @ lyr.lora_A["default"].weight.float())
y_merged = (x.float() @ W.T)
print(f"layer 0 q_proj: adapter vs W + (alpha/r)·B·A, max abs diff {(y_adapter.float() - y_merged).abs().max().item():.4f}")
merged = model.merge_and_unload()
merged.save_pretrained(out)
AutoTokenizer.from_pretrained(args.model).save_pretrained(out)
print("wrote", out)
