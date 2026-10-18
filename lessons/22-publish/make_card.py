"""Lesson 22: write a Hugging Face model card for one of our checkpoints, from the measured results.

    uv run -q lessons/22-publish/make_card.py own-mixed           # -> models/qwen3-8b-own-mixed/README.md
    uv run -q lessons/22-publish/make_card.py own-imatrix

Reads the recipe (lesson 20), the evaluation of every checkpoint (lesson 21) and the BF16 reference, and
writes README.md into the checkpoint folder, ready for `hf upload`. Nothing is uploaded here.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
EVAL = ROOT / "lessons/21-shootout/results/eval/raw"
L20 = ROOT / "lessons/20-own-recipe/results"
CKPT = {"own-mixed": "models/qwen3-8b-own-mixed", "own-imatrix": "models/qwen3-8b-own-imatrix"}
COMPARE = ["bf16", "fp8-qwen", "nvfp4-nvidia", "modelopt-nvfp4-awq", "llmc-nvfp4", "own-imatrix", "own-mixed", "exl3-4.0bpw"]


def row(name):
    f = EVAL / f"{name}.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    kl = r.get("kl", {})
    pct = lambda t: f"{100 * r[t]['accuracy']:.1f}" if t in r else "-"
    return (f"| {name} | {r['checkpoint_gb']:.1f} GB | {kl.get('kl_mean', 0):.4f} | {r.get('perplexity', 0):.3f} | "
            f"{pct('gsm8k')} | {pct('mmlu')} | {r.get('speed', {}).get('decode_tok_s_single', '-')} | "
            f"{r.get('speed', {}).get('throughput_tok_s_c32', '-')} |")


def describe(groups):
    """['L0.qkv', 'L6.down', ...] -> 'qkv of layers 0, 1, ...; down of layer 6'"""
    by = {}
    for g in groups:
        L, kind = g[1:].split(".")
        by.setdefault(kind, []).append(int(L))
    return "; ".join(f"`{k}` of layer{'s' if len(v) > 1 else ''} {', '.join(map(str, sorted(v)))}" for k, v in by.items())


def main(name: str):
    out = ROOT / CKPT[name]
    q = json.loads((L20 / f"quant_{name}.json").read_text())
    fp8 = json.loads((L20 / "fp8_groups.json").read_text())["groups"] if name == "own-mixed" else []
    rows = [r for r in (row(n) for n in COMPARE) if r]
    me = json.loads((EVAL / f"{name}.json").read_text())
    card = f"""---
license: apache-2.0
base_model: Qwen/Qwen3-8B
base_model_relation: quantized
library_name: vllm
pipeline_tag: text-generation
tags: [nvfp4, fp4, quantized, compressed-tensors, llm-compressor, blackwell, dgx-spark]
---

# Qwen3-8B · NVFP4 {"+ FP8 mixed precision" if fp8 else "with importance-weighted scales"}

A 4-bit **NVFP4** (W4A4) quantization of [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) for NVIDIA Blackwell GPUs,
made and measured on a DGX Spark (GB10) as part of the [blackwell_intro](https://github.com/vlmoon99/blackwell_intro) course
(lessons 20-21).

## Recipe

- Tool: llm-compressor 0.13.0, `compressed-tensors` format (loads in vLLM).
- {q['nvfp4 linears']} linear layers in **NVFP4** (FP4 E2M1 values, FP8 scale per 16, FP32 global scale), weights and activations.
  Block scales chosen by an **importance-weighted search** (`imatrix_mse` observer): each block's scale minimizes the
  rounding error weighted by E[x²] of its input channels.
{f"- {q['fp8 linears']} linear layers ({len(fp8)} fused groups) in **FP8** (per-channel weights, per-token dynamic activations): the groups that measured most sensitive to 4-bit per parameter. {describe(fp8)}." if fp8 else ""}
- `lm_head` and embeddings stay BF16.
- Calibration: 512 conversations × up to 2,048 tokens of `HuggingFaceH4/ultrachat_200k`.
- Size: {q['size on disk GB']} GB (BF16: 16.4 GB).

## Evaluation

Same harness for every row, vLLM on one DGX Spark, greedy, thinking off. KL is vs BF16 over 130,944 wikitext-2 tokens
(top-100 approximation). GSM8K: first 500 test questions. MMLU: 20 per subject (1,140). Speeds: one stream, and 32 concurrent streams.

| model | size | KL vs BF16 | perplexity | GSM8K | MMLU | tok/s (1 user) | tok/s (32 users) |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Pick by use: this checkpoint serves many users fast on FP4 tensor cores (W4A4). For the best quality at 4 bits with one
user, EXL3 (exllamav3, weights-only) is clearly better on the same tests; for no measurable loss at all, FP8.

Paired against BF16 on the same questions: GSM8K {me.get('gsm8k_paired', {}).get('diff', 0) * 100:+.1f} ± {me.get('gsm8k_paired', {}).get('ci95', 0) * 100:.1f} pts,
MMLU {me.get('mmlu_paired', {}).get('diff', 0) * 100:+.1f} ± {me.get('mmlu_paired', {}).get('ci95', 0) * 100:.1f} pts.

## Use

```bash
vllm serve <this repo> --max-model-len 8192
```

Needs a GPU with FP4 tensor cores (Blackwell: B200, RTX 50xx, GB10) for the W4A4 path.

## Limits

Measured on one model size and a modest benchmark subset; the confidence intervals above are real. Not tested with
thinking mode on, long contexts (> 4k) or non-English text.
"""
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(card)
    print(card)


if __name__ == "__main__":
    for n in sys.argv[1:] or ["own-mixed"]:
        main(n)
