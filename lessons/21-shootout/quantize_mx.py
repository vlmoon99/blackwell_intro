"""Lesson 21: the MX contenders, with llm-compressor (bi-llmc image from lesson 18). No calibration data needed:
MX scales are powers of two computed from each block of 32, and MX activations are quantized on the fly.

    python3 lessons/21-shootout/quantize_mx.py mxfp4 mxfp4a16
"""
import json
import pathlib
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = pathlib.Path(__file__).resolve().parent / "results"
PRESET = {"mxfp4": "MXFP4", "mxfp4a16": "MXFP4A16"}   # W4A4 and weight-only


def main(name):
    out = ROOT / "models" / f"qwen3-8b-{name}"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda")
    t0 = time.time()
    oneshot(model=model, recipe=QuantizationModifier(targets="Linear", scheme=PRESET[name], ignore=["lm_head"]))
    t = time.time() - t0
    if out.exists():
        shutil.rmtree(out)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    rep = {"name": name, "scheme": PRESET[name], "quantize s": round(t, 1),
           "size on disk GB": round(sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9, 2)}
    RES.mkdir(exist_ok=True)
    (RES / f"quant_{name}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep))


if __name__ == "__main__":
    for n in sys.argv[1:] or PRESET:
        main(n)
