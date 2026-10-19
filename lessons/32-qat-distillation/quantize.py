"""Lesson 32: turn a merged BF16 model into a real NVFP4 (W4A4) checkpoint with *exactly* lesson 18's recipe
(llm-compressor 0.13.0, NVFP4 preset, scale = amax / 6, 512 x 2048 tokens of ultrachat for the activation scales).
Same recipe as the `llmc-nvfp4` baseline, so any difference comes from the training, not the export.

Runs inside the bi-llmc image (see quantize.sh):
    python3 lessons/32-qat-distillation/quantize.py models/qwen3-8b-distill-merged
"""
import json
import pathlib
import shutil
import sys
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = pathlib.Path(__file__).resolve().parent / "results"
N, L = 512, 2048


def main(src: str):
    src_p = ROOT / src
    out = ROOT / "models" / (src_p.name.replace("-merged", "") + "-nvfp4")
    tok = AutoTokenizer.from_pretrained(src_p)
    model = AutoModelForCausalLM.from_pretrained(src_p, dtype=torch.bfloat16, device_map="cuda")
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{N}]").shuffle(seed=42)
    ds = ds.map(lambda ex: {"text": tok.apply_chat_template(ex["messages"], tokenize=False)})
    ds = ds.map(lambda ex: tok(ex["text"], padding=False, max_length=L, truncation=True, add_special_tokens=False),
                remove_columns=ds.column_names)
    t0 = time.time()
    oneshot(model=model, recipe=QuantizationModifier(targets="Linear", scheme="NVFP4", ignore=["lm_head"]),
            dataset=ds, max_seq_length=L, num_calibration_samples=N)
    if out.exists():
        shutil.rmtree(out)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    rep = {"source": src, "checkpoint": str(out.relative_to(ROOT)), "quantize s": round(time.time() - t0, 1),
           "size on disk GB": round(sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9, 2)}
    RES.mkdir(exist_ok=True)
    (RES / f"quant_{out.name}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
