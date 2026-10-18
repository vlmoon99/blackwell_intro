---
license: apache-2.0
base_model: Qwen/Qwen3-8B
base_model_relation: quantized
library_name: vllm
pipeline_tag: text-generation
tags: [nvfp4, fp4, quantized, compressed-tensors, llm-compressor, blackwell, dgx-spark]
---

# Qwen3-8B · NVFP4 + FP8 mixed precision

A 4-bit **NVFP4** (W4A4) quantization of [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) for NVIDIA Blackwell GPUs,
made and measured on a DGX Spark (GB10) as part of the [blackwell_intro](https://github.com/vlmoon99/blackwell_intro) course
(lessons 20-21).

## Recipe

- Tool: llm-compressor 0.13.0, `compressed-tensors` format (loads in vLLM).
- 176 linear layers in **NVFP4** (FP4 E2M1 values, FP8 scale per 16, FP32 global scale), weights and activations.
  Block scales chosen by an **importance-weighted search** (`imatrix_mse` observer): each block's scale minimizes the
  rounding error weighted by E[x²] of its input channels.
- 76 linear layers (26 fused groups) in **FP8** (per-channel weights, per-token dynamic activations): the groups that measured most sensitive to 4-bit per parameter. `qkv` of layers 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24; `down` of layer 6.
- `lm_head` and embeddings stay BF16.
- Calibration: 512 conversations × up to 2,048 tokens of `HuggingFaceH4/ultrachat_200k`.
- Size: 6.69 GB (BF16: 16.4 GB).

## Evaluation

Same harness for every row, vLLM on one DGX Spark, greedy, thinking off. KL is vs BF16 over 130,944 wikitext-2 tokens
(top-100 approximation). GSM8K: first 500 test questions. MMLU: 20 per subject (1,140). Speeds: one stream, and 32 concurrent streams.

| model | size | KL vs BF16 | perplexity | GSM8K | MMLU | tok/s (1 user) | tok/s (32 users) |
|---|---|---|---|---|---|---|---|
| bf16 | 16.4 GB | 0.0000 | 10.192 | 94.0 | 71.1 | 14.0 | 397.8 |
| fp8-qwen | 9.4 GB | 0.0163 | 10.319 | 95.0 | 70.8 | 23.1 | 669.0 |
| nvfp4-nvidia | 6.4 GB | 0.1199 | 10.501 | 93.4 | 67.4 | 39.5 | 1100.1 |
| modelopt-nvfp4-awq | 6.4 GB | 0.1004 | 10.646 | 94.0 | 70.4 | 39.0 | 999.9 |
| llmc-nvfp4 | 6.4 GB | 0.1163 | 10.581 | 93.8 | 69.4 | 39.1 | 1004.4 |
| own-imatrix | 6.4 GB | 0.1105 | 10.490 | 93.6 | 68.6 | 39.2 | 1002.9 |
| own-mixed | 6.7 GB | 0.0967 | 10.466 | 93.6 | 68.6 | 36.9 | 952.4 |
| exl3-4.0bpw | 6.0 GB | 0.0197 | 10.339 | 94.0 | 70.9 | 44.5 | 720.5 |

Pick by use: this checkpoint serves many users fast on FP4 tensor cores (W4A4). For the best quality at 4 bits with one
user, EXL3 (exllamav3, weights-only) is clearly better on the same tests; for no measurable loss at all, FP8.

Paired against BF16 on the same questions: GSM8K -0.4 ± 1.8 pts,
MMLU -2.5 ± 1.6 pts.

## Use

```bash
vllm serve <this repo> --max-model-len 8192
```

Needs a GPU with FP4 tensor cores (Blackwell: B200, RTX 50xx, GB10) for the W4A4 path.

## Limits

Measured on one model size and a modest benchmark subset; the confidence intervals above are real. Not tested with
thinking mode on, long contexts (> 4k) or non-English text.
