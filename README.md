# Blackwell Intro

A hands-on introduction to NVIDIA Blackwell, run on a **DGX Spark (GB10)**. It starts from a plain matrix multiplication and works down to tensor-core instructions, then up to NVFP4 quantization of open-weight LLMs and building your own quantization recipe.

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
| **Part 3 · Triton** ||||
| 06 | First Triton kernel | B | ⏳ |
| 07 | Tiled matmul in Triton vs cuBLAS | B | ⏳ |
| 08 | FP8 and block-scaled FP4 in Triton (`tl.dot_scaled`) | B | ⏳ |
| **Part 4 · CUDA C++** ||||
| 09 | Naive CUDA matmul → shared-memory tiling | C | ⏳ |
| 10 | Tensor cores by hand: WMMA → `mma.sync` PTX | C | ⏳ |
| 11 | The FP4 block-scaled MMA instruction (`kind::mxf4nvf4`) | C | ⏳ |
| 12 | CUTLASS NVFP4 GEMM + profiling with Nsight Compute | C | ⏳ |
| **Part 5 · Business** ||||
| 13 | Why NVIDIA is so expensive | – | ⏳ |
| **Part 6 · Quantization** ||||
| 14 | Number formats by hand: INT8, FP8, MXFP4, NVFP4 | A | ⏳ |
| 15 | Why fewer bytes = faster tokens | A | ⏳ |
| 16 | Quantize a model with NVIDIA ModelOpt | A | ⏳ |
| 17 | Quantize with llm-compressor (+ GPTQ) | A | ⏳ |
| 18 | Evaluation harness: KL divergence, perplexity, tasks, speed | A | ⏳ |
| 19 | **Your own recipe**: layer sensitivity, mixed precision, calibration | A | ⏳ |
| 20 | Shootout: NVFP4 vs FP8 vs EXL3 vs MXFP4 | A | ⏳ |
| 21 | (optional) Publish to Hugging Face | – | ⏳ |
| Bonus | Two Sparks over the CX7 link (tensor parallel) | – | ⏳ |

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
```

## Hardware used

DGX Spark: NVIDIA GB10 (Blackwell GPU, `sm_121`, 48 SMs) + Grace CPU (10× Cortex-X925 + 10× Cortex-A725), 128 GB LPDDR5x unified memory, driver 580, CUDA 13, PyTorch 2.14 (cu130).

## License

MIT
