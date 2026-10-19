# 25 · Serving engines on GB10: vLLM, SGLang, TensorRT-LLM, llama.cpp

**Goal:** lesson 23 built an engine that serves one user from a Python loop. Real deployments use a *serving engine*. Here we run the four big ones on one DGX Spark with the same Qwen3-8B, benchmark them with one client, and see what each one adds and what it costs.

```bash
PLAN=1 bash lessons/25-serving-engines/run.sh          # what would run, nothing starts
bash lessons/25-serving-engines/run.sh                 # all engines x formats, one at a time (~35 min)
bash lessons/25-serving-engines/run.sh vllm:nvfp4 llamacpp:q4_k_m    # a selection
uv run -q lessons/25-serving-engines/report.py         # tables + chart from results/raw/
```

Every server listens on `127.0.0.1` only, gets a 70 GB memory cap and ~45% of the GPU memory pool, and is stopped before the next one starts. One client, [bench.py](bench.py) (standard library only), talks to all of them through the same OpenAI-compatible `/v1/completions` streaming API.

## 1. What a serving engine adds to lesson 23

| Piece | Lesson 23's engine | A serving engine |
|---|---|---|
| Interface | a Python function | an HTTP server with the OpenAI API (`/v1/completions`, `/v1/chat/completions`), streaming |
| Many users | one at a time | **continuous batching**: a scheduler adds and removes requests from the running batch at every step |
| KV cache | one contiguous tensor per sequence | **paged** (lesson 24): fixed-size blocks, no fragmentation, many more users fit |
| Shared prompts | recomputed | **prefix caching**: identical prompt starts (system prompts, chat history) reuse their KV blocks |
| Launch overhead | CUDA graph for one shape | CUDA graphs for a set of batch sizes |
| Long prompts | block every user while prefilling | **chunked prefill**: prompt work is split and interleaved with other users' decode steps (lesson 26) |
| Formats | BF16 | quantized kernels per format (FP8, NVFP4, INT4: lesson 18), speculative decoding (lesson 27) |

The model maths is the same as in lesson 23. The engines differ in scheduling, kernels and how well they're tuned for a given GPU. For GB10 (`sm_121`, aarch64) that last part matters: it's a new, small target.

## 2. The four engines on GB10

| Engine | What it is | How we run it on GB10 | Version | Formats tested |
|---|---|---|---|---|
| **vLLM** | the most widely used open engine; PagedAttention came from it | the GB10 build used since lesson 17 (`vllm-node:latest`) | vLLM 0.23.1rc1 (dev build, July 2026) | BF16, FP8, NVFP4 |
| **SGLang** | open engine focused on scheduling and prefix reuse (RadixAttention) | official image `lmsysorg/sglang:v0.5.22-cu130-runtime` (arm64 + CUDA 13) | SGLang 0.5.22, PyTorch 2.14.1 + CUDA 13.0 | BF16, FP8, NVFP4 |
| **TensorRT-LLM** | NVIDIA's engine; PyTorch backend with NVIDIA's own kernels | NGC image `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc0` (arm64 build), server `trtllm-serve` | TensorRT-LLM 1.4.0rc0, PyTorch 2.14.0a0 (NGC 26.08) | BF16, NVFP4 (FP8 fails to start, section 4) |
| **llama.cpp** | C/C++ engine, GGUF files, runs everywhere | official image `ghcr.io/ggml-org/llama.cpp:server-cuda` (arm64) | llama.cpp build 11718 (commit 547208d) | GGUF Q8_0, Q4_K_M |

Same weights everywhere where possible: `Qwen/Qwen3-8B` (BF16), `Qwen/Qwen3-8B-FP8` (Qwen's block FP8) and `nvidia/Qwen3-8B-NVFP4` (ModelOpt NVFP4, lesson 19). llama.cpp can't read safetensors checkpoints; it uses Qwen's official GGUF files (`Qwen/Qwen3-8B-GGUF`): Q8_0 (8.5 bits per weight) and Q4_K_M (4-bit k-quants, ~4.9 bits per weight with some layers at 6 bits).

What we checked before running anything on the GPU (all four images are arm64):

- **No image is compiled for `sm_121` by name.** SGLang's PyTorch ships kernels for `sm_80 … sm_120`; TensorRT-LLM's for `sm_80 … sm_120` plus `compute_120` PTX. That's fine: GB10 is `sm_121`, the same family as `sm_120` (consumer Blackwell), and a GPU runs machine code built for an earlier minor version of its own major version. What can go wrong is a library that checks for an *exact* list of GPUs (lesson 18 saw vLLM print a wrong "no native FP4" warning for this reason), so the results section notes which kernels each engine picked.
- **TensorRT-LLM can't even print `--help` without a GPU driver** (it loads `libcuda` on import). Its flags were read from the source in the image.
- llama.cpp's official image starts in a second and needs nothing else; GGUF is its own format, so it gets its own files.

## 3. How the benchmark works

[bench.py](bench.py) sends the same 589-token prompt to every engine and asks for exactly 256 tokens (greedy, `ignore_eos`). For 1, 8 and 32 users at once it measures, on the client side, so every engine is judged the same way:

- **TTFT**, time to first token: queueing + prefill.
- **ITL**, inter-token latency: the gap between streamed tokens. Its p99 shows stalls (a long prefill of another user, a scheduler hiccup).
- **per-user tok/s**: how fast one user sees text appear.
- **total tok/s**: all users' tokens ÷ wall time. What the hardware delivers.

**One caveat about TTFT.** Every request uses the same prompt, and all four engines cache prompt prefixes by default (vLLM's log: 95.5% prefix-cache hit rate; SGLang: 588 of 589 tokens cached; TensorRT-LLM: block reuse on; llama.cpp: per-slot prompt cache). So TTFT here is mostly *a cache hit plus scheduling*, not a real prefill. Lessons 23 and 26 measure prefill directly. Decode speed, which is most of each request, is unaffected.

The single-user number is compared with the bandwidth bound from lesson 16: 245 GB/s (its first run; a re-run measured 261, so these bounds are ~6% loose) ÷ bytes read per token (weights minus the embedding table: BF16 15.1 GB, FP8 8.3 GB, NVFP4 5.2 GB, GGUF from the file sizes).

## 4. Results

Measured on one GB10 with nothing else on the GPU ([engines.md](results/engines.md), raw per run in `results/raw/`):

![engines](results/engines.png)

| Engine | Format | Startup | tok/s (1 user) | % of bound | total tok/s (8) | total tok/s (32) | per-user tok/s (32) | ITL p99 (32) |
|---|---|---|---|---|---|---|---|---|
| vLLM | BF16 | 211 s | 13.8 | 85% | 115 | 416 | 13.1 | 81 ms |
| SGLang | BF16 | 197 s | 13.8 | 85% | 115 | 425 | 13.4 | 80 ms |
| TensorRT-LLM | BF16 | 141 s | 13.8 | 86% | 115 | 414 | 13.0 | 81 ms |
| vLLM | FP8 | 211 s | 23.0 | 78% | 182 | 711 | 22.5 | 49 ms |
| SGLang | FP8 | 218 s | **25.1** | **85%** | **202** | **720** | 22.7 | 49 ms |
| TensorRT-LLM | FP8 | fails to start | | | | | | |
| vLLM | NVFP4 | 120 s | 38.4 | 82% | **320** | **1,152** | 36.5 | 31 ms |
| SGLang | NVFP4 | 172 s | 35.6 | 76% | 292 | 993 | 31.3 | 35 ms |
| TensorRT-LLM | NVFP4 | 105 s | **39.1** | **83%** | 311 | 1,148 | 36.3 | 31 ms |
| llama.cpp | Q8_0 (8.7 GB) | 26 s | 26.6 | 87% | 154 | 293 | 10.1 | 769 ms |
| llama.cpp | Q4_K_M (5.0 GB) | **20 s** | **42.1** | 80% | 214 | 351 | 12.1 | 681 ms |

All 410 timed requests (plus warm-ups) completed with exactly 256 tokens each, no errors.

### What you're seeing

1. **At BF16 the three big engines are identical**: 13.8 tok/s for one user, 414-425 for 32. One user is pure weight reading, and all three read 15 GB per token at ~85% of the bandwidth. With the same weights and the same memory, there is little left for software to win. The engine choice only starts to matter once the formats and kernels differ.
2. **NVFP4: vLLM and TensorRT-LLM tie, SGLang trails by 9-14%.** vLLM uses FlashInfer's CUTLASS FP4 GEMM (`FlashInferCutlassNvFp4LinearKernel`); TensorRT-LLM picks among CUTLASS, cuBLASLt and CUDA-core FP4 kernels by autotuning. SGLang ran with `fp4_gemm_runner_backend: auto`; it most likely chose a slower FP4 kernel for small batches on `sm_121`, but its log doesn't say which, so that's not proven.
3. **FP8: SGLang is slightly ahead of vLLM** (25.1 vs 23.0 tok/s for one user, 202 vs 182 at 8 users; nearly equal at 32). The checkpoint is Qwen's *block-scaled* FP8 (one scale per 128×128 tile), so this compares each engine's block-FP8 GEMM, a newer and less tuned path than per-tensor FP8 (lesson 18).
4. **TensorRT-LLM can't run block-FP8 on GB10, and the reason is a version check.** The traceback ends in its own C++ op `trtllm::fp8_block_scaling_gemm_impl`: `RuntimeError: Scale dtype must be Int32`. The Python layer that calls it (`_torch/modules/linear.py`) has a special path for consumer Blackwell, `elif sm_version == 120:`, which transforms the activation scales into the layout this kernel expects (most likely power-of-two exponents packed four to an `int32`). GB10 reports **121**, misses that branch, falls into the generic path that makes FP32 scales, and the kernel rejects them. Same family of bug as lesson 18's wrong "no native FP4" warning: code that lists exact GPU versions instead of families. A one-line fix (`in (120, 121)`) would very likely make it run, but we didn't patch the image.
5. **All three engines honoured the FP8 KV cache in NVIDIA's NVFP4 checkpoint** (`kv_cache_quant_algo: FP8`, lesson 26): vLLM `fp8_e4m3` (with scale 1.0, because the checkpoint has no k/v scales, so a small accuracy cost is possible), SGLang `torch.float8_e4m3fn`, TensorRT-LLM 73,728 bytes/token (half of BF16's 147,456). So the NVFP4 rows compare like with like across engines, but they are "NVFP4 weights + FP8 KV cache", not weights only. In this benchmark the FP8 KV doesn't show in speed: NVFP4 is 2.8× BF16 both at 1 user and at 32 (vLLM), because 32 users × ~850 tokens of context is still small next to the weights. It shows in capacity: vLLM fits 668k tokens of KV cache vs 261k for BF16 (FP8 halves the bytes per token, and the smaller weights leave more memory), and in speed at long contexts and many users (lesson 26).
6. **llama.cpp wins for one user and loses badly for many.** Q4_K_M decodes at 42.1 tok/s, the fastest single-user number here: like Marlin in lesson 18, k-quants decode 4-bit weights in registers, with no activation quantization at batch 1. But with 32 users it delivers 351 tok/s total (vs 1,150) and 12 tok/s each, with 0.7 s stalls (ITL p99). Its log shows some 589-token prompts taking up to 4.5 s to process in the 32-user round. Likely causes: kernels tuned for small batches, and a scheduler that doesn't separate prefill from decode as carefully as the big engines; not proven here. It's built to run on anything, not to serve many users.
7. **Startup**: llama.cpp 20-26 s, the others 2-3.5 minutes (loading, CUDA graph capture, autotuning, memory profiling). llama.cpp's first two requests after start took 12 s of prompt processing (49 tok/s, ~20× slower than later), likely one-time kernel setup; and its single-user TTFT of ~1 s stayed high even when only 1 prompt token had to be processed (976 ms in its log). Neither cause is proven by the logs.

**Choosing:** for one user on a Spark, llama.cpp Q4_K_M is the fastest and simplest. For serving several people, vLLM or TensorRT-LLM with NVFP4 (~3× llama.cpp's throughput at 32 users). SGLang is within ~10%, and its strengths (prefix reuse, structured output) don't show in this benchmark.

## Go deeper

- **The TensorRT-LLM FP8 fix:** in `tensorrt_llm/_torch/modules/linear.py`, the FP8 block-scale `apply` dispatches with `elif sm_version == 120:`. Patching it to accept 121 in a derived image is a good exercise; re-run `run.sh trtllm:fp8` afterwards.
- **Same engine, different settings:** `--max-num-seqs`, `--max-num-batched-tokens`, `--enable-prefix-caching` (vLLM); `--chunked-prefill-size`, `--schedule-policy` (SGLang). Lesson 26 sweeps the batching knobs with vLLM.
- **Chat vs completions:** we use `/v1/completions` so no chat template or thinking mode gets in the way. Real chat traffic adds the template, and Qwen3's `<think>` blocks unless `enable_thinking=False`.
- **Mia's AI Lab** publishes serving recipes for Sparks (engine, flags, patches) for bigger models. Those are tuned versions of exactly this kind of setup.
