# Blackwell Intro

A hands-on introduction to NVIDIA Blackwell, run on a **DGX Spark (GB10)**. It starts from a plain matrix multiplication and works down to tensor-core instructions, then up to NVFP4 quantization of open-weight LLMs, building your own quantization recipe, custom inference, training and fine-tuning, and finally two Sparks working together.

Every lesson is a short README plus scripts you can run. **Every number in this repo was measured on a real DGX Spark**, except spec-sheet numbers, which are marked.

## Headline results (DGX Spark, GB10)

Same 8192³ matmul, same ~85 W of GPU power ([lesson 04](lessons/04-precision-ladder/)):

| FP32 | BF16 | FP8 | NVFP4 |
|---|---|---|---|
| 16 TFLOPS | 84 TFLOPS | 167 TFLOPS | **296 TFLOPS (18×)** |

But memory bandwidth is only ~217 GB/s ([lesson 02](lessons/02-roofline/)). Chatting with one user is limited by memory, not maths. That's why 4-bit quantization makes LLMs faster on this machine.

## Roadmap

| # | Lesson | Level | Status |
|---|---|---|---|
| **Part 1 · The hardware** ||||
| 00 | [Setup](lessons/00-setup/) | – | ✅ |
| 01 | [What's inside GB10](lessons/01-inside-gb10/): SMs, tensor cores, unified memory, `sm_100` vs `sm_121` | – | ✅ |
| 02 | [The roofline](lessons/02-roofline/): memory vs maths, and why LLM chat is memory-bound | A | ✅ |
| **Part 2 · Matmul from PyTorch** ||||
| 03 | [CPU vs GPU matmul](lessons/03-cpu-vs-gpu-matmul/) | A | ✅ |
| 04 | [Precision ladder](lessons/04-precision-ladder/): FP32 → BF16 → FP8 → NVFP4 | A | ✅ |
| 05 | [GB10 vs A100 / H100 / B200](lessons/05-vs-previous-gens/) | A | ✅ |
| **Part 3 · Math toolkit** ||||
| 06 | [Math refresher](lessons/06-math-toolkit/): linear algebra, calculus, ODEs, probability, statistics, information theory, floating point, quantization, optimization, napkin maths | A | ✅ |
| **Part 4 · Triton** ||||
| 07 | [First Triton kernel](lessons/07-first-triton-kernel/) | B | ✅ |
| 08 | [Tiled matmul in Triton vs cuBLAS](lessons/08-triton-matmul/) | B | ✅ |
| 09 | [FP8 and block-scaled FP4 in Triton (`tl.dot_scaled`)](lessons/09-triton-fp8-fp4/) | B | ✅ |
| **Part 5 · CUDA C++** ||||
| 10 | [Naive CUDA matmul → shared-memory tiling](lessons/10-cuda-matmul-tiling/) | C | ✅ |
| 11 | [Tensor cores by hand: WMMA → `mma.sync` PTX](lessons/11-tensor-cores-mma/) | C | ✅ |
| 12 | [The FP4 block-scaled MMA instruction (`kind::mxf4nvf4`)](lessons/12-fp4-block-scaled-mma/) | C | ✅ |
| 13 | [CUTLASS NVFP4 GEMM + profiling with Nsight Compute](lessons/13-cutlass-and-profiling/) | C | ✅ |
| **Part 6 · Business** ||||
| 14 | [Why NVIDIA is so expensive](lessons/14-why-nvidia-is-expensive/) | – | ✅ |
| **Part 7 · Quantization** ||||
| 15 | [Number formats by hand: INT8, FP8, MXFP4, NVFP4](lessons/15-formats-by-hand/) | A | ✅ |
| 16 | [Why fewer bytes = faster tokens](lessons/16-fewer-bytes-faster-tokens/) | A | ✅ |
| 17 | [Quantize a model with NVIDIA ModelOpt](lessons/17-modelopt/) | A | ✅ |
| 18 | [Quantize with llm-compressor (+ GPTQ)](lessons/18-llm-compressor/) | A | ✅ |
| 19 | [Evaluation harness: KL divergence, perplexity, tasks, speed](lessons/19-eval-harness/) | A | ✅ |
| 20 | [**Your own recipe**: layer sensitivity, mixed precision, calibration](lessons/20-own-recipe/) | A | ✅ |
| 21 | [Shootout: NVFP4 vs FP8 vs EXL3 vs MXFP4](lessons/21-shootout/) | A | ✅ |
| 22 | [(optional) Publish to Hugging Face](lessons/22-publish/) | – | ✅ |
| **Part 8 · Custom inference** ||||
| 23 | [An inference engine from scratch: decode loop, KV cache, sampling](lessons/23-inference-from-scratch/) | A | ✅ |
| 24 | [Attention kernels: FlashAttention (online softmax), paged KV cache](lessons/24-attention-kernels/) | B | ✅ |
| 25 | [Serving engines on GB10: vLLM, SGLang, TensorRT-LLM, llama.cpp](lessons/25-serving-engines/) | A | ✅ |
| 26 | [Batching and throughput: prefill vs decode, concurrency curves](lessons/26-batching-throughput/) | A | ✅ |
| 27 | [Speculative decoding: draft models, EAGLE, MTP](lessons/27-speculative-decoding/) | A | ✅ |
| **Part 9 · Training and fine-tuning** ||||
| 28 | [Train a tiny GPT from scratch, measure MFU](lessons/28-tiny-gpt/) | A | ✅ |
| 29 | [Memory in practice: full fine-tune vs LoRA vs QLoRA on 128 GB](lessons/29-finetune-memory/) | A | ✅ |
| 30 | [LoRA fine-tune Qwen3-8B on your own data + evaluation](lessons/30-lora-finetune/) | A | ✅ |
| 31 | [Low-precision training: FP8 and NVFP4](lessons/31-low-precision-training/) | A/B | ✅ |
| 32 | [Recover quantization loss: QAT and distillation](lessons/32-qat-distillation/) | A | ✅ |
| 33 | [Preference and RL tuning: DPO, GRPO](lessons/33-dpo-grpo/) | A | ✅ |
| **Part 10 · Beyond LLMs** ||||
| 34 | [Diffusion (image/video), embeddings, speech on the Spark](lessons/34-beyond-llms/) | A | ✅ |
| **Part 11 · Two Sparks** ||||
| 35 | [The CX7 link: NCCL bandwidth and latency between two Sparks](lessons/35-cx7-link/) | A | ✅ |
| 36 | [Tensor and pipeline parallel inference: when 2 Sparks beat 1](lessons/36-parallel-inference/) | A | ✅ |
| 37 | [Distributed training and fine-tuning: DDP, FSDP](lessons/37-distributed-training/) | A | ✅ |
| 38 | [Capstone: the biggest model across two Sparks, with your own recipe](lessons/38-capstone/) | A | ✅ |

Levels: **A** = PyTorch only · **B** = Triton (Python-like GPU kernels) · **C** = CUDA C++ / PTX.

## Quick start

```bash
git clone git@github.com:vlmoon99/blackwell_intro.git && cd blackwell_intro
uv sync
uv run -q lessons/00-setup/check_env.py
uv run -q lessons/02-roofline/roofline.py
uv run -q lessons/04-precision-ladder/precision_ladder.py
```

## Layout

```
common/bench.py     timing with CUDA events, power sampling, result tables
common/formats.py   FP4 / NVFP4 / MX formats written out by hand
lessons/NN-name/    README.md + scripts + results/ (measured tables and charts)
PLAN.md             how this series was planned and why
PROGRESS.md         what is done, what is next, how to resume
```

## Hardware used

DGX Spark: NVIDIA GB10 (Blackwell GPU, `sm_121`, 48 SMs) + Grace CPU (10× Cortex-X925 + 10× Cortex-A725), 128 GB LPDDR5x unified memory, driver 580, CUDA 13, PyTorch 2.14 (cu130).

## License

MIT
