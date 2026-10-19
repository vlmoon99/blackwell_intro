"""Lesson 20 · Step 2: turn the measurements of step 1 into real checkpoints with llm-compressor.

Runs inside the bi-llmc image from lesson 18 (see quantize.sh):
    python3 lessons/20-own-recipe/quantize.py imatrix      # NVFP4 W4A4, block scales by importance-weighted search
    python3 lessons/20-own-recipe/quantize.py mixed        # the same, plus FP8 for the groups in fp8_groups.json
    python3 lessons/20-own-recipe/quantize.py imatrix-a16  # weights-only NVFP4 with the same search (experiment D)
    python3 lessons/20-own-recipe/quantize.py imatrix-a16-norm3  # the same with llm-compressor's default norm (E)

Lesson 18's `nvfp4` is the baseline: same format, scale = amax / 6 ("minmax").
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import time

import torch
from compressed_tensors.quantization import preset_name_to_scheme
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
MODEL_ID = "Qwen/Qwen3-8B"
NUM_SAMPLES, MAX_LEN = 512, 2048   # same calibration as lesson 18, so only the recipe differs


def calibration_data(tok):
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{NUM_SAMPLES}]").shuffle(seed=42)
    ds = ds.map(lambda ex: {"text": tok.apply_chat_template(ex["messages"], tokenize=False)})
    return ds.map(lambda ex: tok(ex["text"], padding=False, max_length=MAX_LEN, truncation=True, add_special_tokens=False),
                  remove_columns=ds.column_names)


def main(name: str):
    out = ROOT / "models" / f"qwen3-8b-own-{name}"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    linears = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"]
    fp8 = set(json.loads((RES / "fp8_groups.json").read_text())["linears"]) if name == "mixed" else set()

    # Exact module names as targets: no regex overlaps, every linear in exactly one group.
    fp4_names = [n for n in linears if n not in fp8]
    # imatrix-a16: weights-only NVFP4 (activations stay BF16), to isolate the weight recipe (experiment D)
    a16 = "a16" in name
    fp4 = preset_name_to_scheme("NVFP4A16" if a16 else "NVFP4", targets=fp4_names)
    # Step 1, experiment B: search each block's scale for the smallest error weighted by E[x^2] of its input
    # channels. llm-compressor collects E[x^2] during calibration ("imatrix", the name comes from llama.cpp).
    fp4.weights.observer = "imatrix_mse"
    if name == "imatrix-a16":
        fp4.weights.observer_kwargs = {"norm": 2.0}
    if name == "imatrix-a16-norm3x":                  # extras/20-imatrix-norm2: the default value, but set explicitly
        fp4.weights.observer_kwargs = {"norm": 3.0}   # squared error, as in step 1 (the default norm is 3)
    groups = {"nvfp4_imatrix": fp4}
    if fp8:
        groups["fp8_dynamic"] = preset_name_to_scheme("FP8_DYNAMIC", targets=sorted(fp8))
    mod = QuantizationModifier(config_groups=groups, ignore=["lm_head"])

    t0 = time.time()
    oneshot(model=model, recipe=mod, dataset=calibration_data(tok), max_seq_length=MAX_LEN,
            num_calibration_samples=NUM_SAMPLES)
    t_q = time.time() - t0
    if out.exists():
        shutil.rmtree(out)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9
    report = {"name": f"own-{name}", "checkpoint": str(out.relative_to(ROOT)), "nvfp4 linears": len(fp4_names),
              "fp8 linears": len(fp8), "weight observer (nvfp4)": "imatrix_mse", "activations": "BF16" if a16 else "NVFP4",
              "observer kwargs": dict(fp4.weights.observer_kwargs or {}), "quantize s": round(t_q, 1),
              "size on disk GB": round(size, 2)}
    RES.mkdir(exist_ok=True)
    (RES / f"quant_own-{name}.json").write_text(json.dumps(report, indent=2))
    if (out / "recipe.yaml").exists():
        shutil.copy(out / "recipe.yaml", RES / f"recipe_own-{name}.yaml")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    for n in sys.argv[1:] or ["imatrix", "mixed"]:
        main(n)
