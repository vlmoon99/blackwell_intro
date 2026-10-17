# Plan

How this series is put together, and why.

## Goals

1. Understand Blackwell hardware: what is special about it, and why NVIDIA can charge what it does.
2. See the power of the chip with real numbers. Start from a plain matmul, compare against earlier generations, then try each new feature (tensor cores, FP8, FP4, block scaling).
3. Understand NVFP4, and how people take open-weight models and quantize them with their own *recipes*. End by building and testing our own.

## Decisions

| Topic | Decision |
|---|---|
| Depth | All three levels in order: **A** PyTorch → **B** Triton → **C** CUDA C++ / PTX / CUTLASS |
| Comparing with older GPUs | Spec sheets for A100 / H100 / B200, plus the precision ladder *inside* GB10 (each step down is roughly one generation of new capability). An optional rented H100 / B200 run comes later. |
| Format | Markdown lessons + runnable `.py` scripts. Results saved as `.md` / `.json` tables and `.png` charts. |
| Language | English |
| Pace | One lesson at a time: write, run on the Spark, commit with measured results, explain, then the reader re-runs it and asks questions |
| Lesson style | Short main text + an optional "Go deeper" section |
| Business | A separate lesson (13), placed after the benchmarks so it rests on measured numbers |
| Quantization goal | Understand the format by hand (14) → use standard tools (16-17) → measure properly (18) → **own recipe** (19) → shootout (20) |
| Environment | `uv` venv for Parts 1-5. Separate Docker containers for ModelOpt, llm-compressor and vLLM, which pin their own PyTorch versions |
| Models | Learning: **Qwen3-8B** (dense, quick to quantize). Real target: **Qwen3.6-35B-A3B** (MoE), for which NVIDIA, RedHat and Mia's AI Lab all publish 4-bit checkpoints to compare against |
| Quality metrics | **KL divergence vs BF16** (main score), perplexity, GSM8K / MMLU subsets (`lm-eval`), plus tokens/s in vLLM |
| Second Spark | Runs long quantization / eval jobs in parallel. A bonus lesson covers 2-Spark tensor parallel. |
| Repo | One commit per lesson, MIT license. Results committed, model weights never. |

## About "recipes"

Community quantizers such as **Mia's AI Lab** (https://mia-ai.net/models, @MiaAI_lab) publish *serving* recipes: launch scripts, settings and patches to run a quantized model fast on 1-4 Sparks. They mostly don't publish *how* the weights were quantized.

NVIDIA (Model Optimizer) and RedHat (llm-compressor) do publish their quantization recipes: which layers stay in BF16, what calibration data they use, which algorithm (max, MSE, GPTQ, AWQ). So Part 6 learns the method from them, then tests our own recipe against everyone's checkpoints.

Mia has also argued that NVFP4 "might not be the best quant for Blackwell" compared with EXL3. Lesson 20 tests that claim with our own measurements.

## Known risks

- **`sm_121` software lags `sm_100`.** Many FP4 kernels (FlashInfer, CUTLASS `sm_100` examples) are datacenter-only. Already seen: PyTorch refuses MXFP4 on GB10 even though the hardware supports it. When something doesn't run, the lesson explains why and works around it.
- **Unified memory.** vLLM can over-allocate and hang the host, so always cap its memory budget.
