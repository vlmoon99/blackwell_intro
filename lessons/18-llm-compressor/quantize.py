"""Lesson 18: quantize Qwen3-8B with llm-compressor, one scheme per run.

Runs inside the bi-llmc image (see Dockerfile / quantize.sh):
    python3 lessons/18-llm-compressor/quantize.py w4a16_gptq

Writes the checkpoint to models/qwen3-8b-<scheme>/ (gitignored) and a small
JSON report (time, memory, size, quantization_config) to results/.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import threading
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / ("build/test" if os.environ.get("BI_MODEL") else "results")
MODEL_ID = os.environ.get("BI_MODEL", "Qwen/Qwen3-8B")  # BI_MODEL=Qwen/Qwen3-0.6B for a quick dry run
TEST = "BI_MODEL" in os.environ

# Calibration set: the same one RedHat's llm-compressor examples use.
DATASET_ID, DATASET_SPLIT = "HuggingFaceH4/ultrachat_200k", "train_sft"
NUM_SAMPLES, MAX_LEN = (32, 512) if os.environ.get("BI_MODEL") else (512, 2048)

# scheme name -> (recipe, needs calibration data?)
SCHEMES = {
    # 4-bit integer weights, group 128, BF16 activations, with GPTQ error compensation (06.08)
    "w4a16_gptq": (lambda: GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]), True),
    # the same format, plain round-to-nearest: the baseline GPTQ has to beat
    "w4a16_rtn": (lambda: QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]), False),
    # NVFP4 weights AND activations (W4A4): activation global scales come from calibration
    "nvfp4": (lambda: QuantizationModifier(targets="Linear", scheme="NVFP4", ignore=["lm_head"]), True),
    # NVFP4 weights only, BF16 activations
    "nvfp4a16": (lambda: QuantizationModifier(targets="Linear", scheme="NVFP4A16", ignore=["lm_head"]), False),
    # FP8 E4M3 weights (per channel) + activations quantized on the fly (per token): no data needed
    "fp8_dynamic": (lambda: QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]), False),
}


def calibration_data(tok):
    ds = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[:{NUM_SAMPLES}]").shuffle(seed=42)

    def to_text(ex):
        return {"text": tok.apply_chat_template(ex["messages"], tokenize=False)}

    def tokenize(ex):
        return tok(ex["text"], padding=False, max_length=MAX_LEN, truncation=True, add_special_tokens=False)

    ds = ds.map(to_text)
    return ds.map(tokenize, remove_columns=ds.column_names)


class MemPeak:
    """Peak of machine-wide used memory (MemTotal - MemAvailable). On a Spark the CPU and GPU share
    one 128 GB pool, so this catches GPU tensors and anything offloaded to the CPU alike."""

    def __enter__(self):
        self.base = self.peak = self.used()
        self.stop = False
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()
        return self

    @staticmethod
    def used() -> float:
        m = dict(l.split(":") for l in open("/proc/meminfo"))
        kb = lambda k: int(m[k].split()[0])
        return (kb("MemTotal") - kb("MemAvailable")) / 1e6  # GB

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, self.used())
            time.sleep(0.5)

    def __exit__(self, *a):
        self.stop = True
        self.t.join()


def dir_size_gb(p: pathlib.Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9


def main(scheme: str):
    make_recipe, needs_data = SCHEMES[scheme]
    out = ROOT / "models" / (f"test-{scheme}" if TEST else f"qwen3-8b-{scheme}")
    torch.cuda.reset_peak_memory_stats()

    mem = MemPeak().__enter__()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    t_load = time.time() - t0

    kw = {}
    if needs_data:
        kw = dict(dataset=calibration_data(tok), max_seq_length=MAX_LEN, num_calibration_samples=NUM_SAMPLES)
    recipe = make_recipe()
    t1 = time.time()
    oneshot(model=model, recipe=recipe, **kw)
    t_quant = time.time() - t1
    mem.__exit__()

    if out.exists():
        shutil.rmtree(out)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)

    qcfg = json.loads((out / "config.json").read_text()).get("quantization_config", {})
    report = {
        "scheme": scheme,
        "checkpoint": str(out.relative_to(ROOT)),
        "calibration": f"{NUM_SAMPLES} x {MAX_LEN} tokens of {DATASET_ID}" if needs_data else "none",
        "load s": round(t_load, 1),
        "quantize s": round(t_quant, 1),
        "peak GPU memory GB": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "peak machine memory added GB": round(mem.peak - mem.base, 1),
        "size on disk GB": round(dir_size_gb(out), 2),
        "quantization_config": qcfg,
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"quant_{scheme}.json").write_text(json.dumps(report, indent=2))
    recipe_file = out / "recipe.yaml"
    if recipe_file.exists():
        (RES / "recipes").mkdir(exist_ok=True)
        shutil.copy(recipe_file, RES / "recipes" / f"{scheme}.yaml")
    print(json.dumps({k: v for k, v in report.items() if k != "quantization_config"}, indent=2))


if __name__ == "__main__":
    for s in sys.argv[1:] or SCHEMES:
        main(s)
