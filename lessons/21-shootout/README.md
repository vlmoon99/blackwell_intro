# 21 · Shootout: NVFP4 vs FP8 vs INT4 vs EXL3 vs MXFP4

**Goal:** put every Qwen3-8B checkpoint from lessons 17-20 and the official ones through the *same* lesson 19 harness on one DGX Spark, add the two contenders we haven't tried (MXFP4, and **EXL3** from a different engine), and answer: which 4-bit format should you use on GB10, for what? PLAN.md asked one specific question: Mia's AI Lab has argued that NVFP4 "might not be the best quant for Blackwell" compared with EXL3. Here's the measurement.

```bash
bash lessons/21-shootout/quantize_mx.sh                         # MXFP4 and MXFP4A16 (seconds, no data)
bash lessons/21-shootout/convert_exl3.sh                        # EXL3 4.0 and 4.5 bpw (~40 min each)
uv run -q lessons/19-eval-harness/eval.py --config lessons/21-shootout/models.json \
    --out lessons/21-shootout/results/eval                      # ~6 min per model, cached per model
uv run -q lessons/21-shootout/plot.py
```

**EXL3** is exllamav3's format (turboderp): trellis-coded quantization in the QTIP family. Instead of rounding each weight to a grid, it encodes weights as paths through a trellis, decoded by a tiny pseudo-random "codebook" function in the kernel. Bits per weight can be any number (4.0, 4.5, …) and are allocated per layer to minimize output error, measured with Hessians like GPTQ. It needs its own engine: [exl3/Dockerfile](exl3/Dockerfile) builds exllamav3 for `sm_121` in about 4 minutes, and [worker_exl3.py](worker_exl3.py) is the lesson 19 worker rewritten for it. It runs the same data, prompts, greedy decoding and speed test, and writes the same files, so eval.py compares both engines in one table. `lm_head` stays 16-bit (`-hb 16`), as in every other checkpoint here.

## 1. The table

Full table: [comparison.md](results/eval/comparison.md) · paired task differences: [paired.md](results/eval/paired.md) · time per metric: [cost.md](results/eval/cost.md).

| Model | Format | Size | KL vs BF16 | p99 | Top-1 | GSM8K | MMLU | tok/s 1 user | tok/s 32 users | TTFT |
|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | BF16 | 16.4 GB | ref | | | 94.0 | 71.1 | 14.0 | 398 | 84 ms |
| fp8-qwen | FP8 blocks 128×128 (Qwen) | 9.4 | 0.016 | 0.17 | 94.7% | 95.0 | 70.8 | 23.1 | 669 | 51 |
| modelopt-fp8 | FP8 per tensor, static act. | 9.4 | 0.014 | 0.14 | 95.0% | 94.0 | 71.8 | **25.6** | 693 | 47 |
| llmc-fp8-dynamic | FP8 per channel, dynamic act. | 9.4 | **0.010** | 0.11 | 95.6% | 95.2 | 71.3 | 25.0 | 669 | 47 |
| nvfp4-nvidia | NVFP4 W4A4 (NVIDIA's) | 6.4 | 0.120 | 1.29 | 86.0% | 93.4 | **67.4** | 39.5 | **1,100** | 35 |
| modelopt-nvfp4 | NVFP4 W4A4 | 6.4 | 0.115 | 1.26 | 86.3% | 92.6 | 69.1 | 38.8 | 990 | 33 |
| modelopt-nvfp4-awq | NVFP4 W4A4 + AWQ (lesson 17 fix) | 6.4 | 0.100 | 1.18 | 87.5% | 94.0 | 70.4 | 39.0 | 1,000 | 32 |
| llmc-nvfp4 | NVFP4 W4A4 | 6.4 | 0.116 | 1.23 | 86.2% | 93.8 | 69.4 | 39.1 | 1,004 | 33 |
| own-mixed | NVFP4 + 10% FP8 (lesson 20) | 6.7 | 0.097 | 1.03 | 87.3% | 93.6 | 68.6 | 36.9 | 952 | 35 |
| llmc-nvfp4a16 | NVFP4 weights only | 6.4 | 0.066 | 0.69 | 89.8% | 95.2 | 68.3 | 40.4 | 923 | 43 |
| llmc-w4a16-rtn | INT4 g128, round to nearest | 6.1 | 0.127 | 1.30 | 85.4% | 92.2 | 69.5 | 42.9 | 959 | 42 |
| llmc-w4a16-gptq | INT4 g128, GPTQ | 6.1 | 0.072 | 0.91 | 89.5% | 93.6 | 69.6 | 42.4 | 946 | 43 |
| **exl3-4.0bpw** | EXL3 4.0 bpw (exllamav3) | **6.0** | **0.020** | 0.24 | 94.2% | 94.0 | 70.9 | **44.5** | 720 | 79 |
| exl3-4.5bpw | EXL3 4.5 bpw | 6.4 | **0.013** | 0.14 | 95.3% | 94.0 | 70.0 | 38.7 | 681 | 86 |
| mxfp4, mxfp4a16 | MXFP4 W4A4 / weights only | 6.2 | refused by vLLM, see section 4 | | | | | | | |

GSM8K and MMLU have ±1.9-2.7 point intervals each; compare models with the paired differences below, not these columns.

![shootout](results/shootout.png)

Paired against BF16 on the same questions (MMLU, the task that moves):

| Model | MMLU vs BF16 | Model | MMLU vs BF16 |
|---|---|---|---|
| exl3-4.0bpw | −0.3 ± 1.4 | llmc-w4a16-gptq | −1.5 ± 1.8 |
| fp8 (all three) | −0.4 to +0.7 | llmc-nvfp4 | −1.8 ± 1.8 |
| modelopt-nvfp4-awq | −0.7 ± 1.9 | modelopt-nvfp4 | −2.0 ± 1.8 |
| exl3-4.5bpw | −1.1 ± 1.2 | own-mixed | −2.5 ± 1.6 |
| llmc-w4a16-rtn | −1.7 ± 1.9 | llmc-nvfp4a16 | −2.8 ± 1.6 |
| | | nvfp4-nvidia | **−3.8 ± 1.8** |

## 2. What you're seeing

1. **EXL3 is the most accurate 4-bit format, by a wide margin.** At 4.0 bits per weight, the smallest file here, its KL (0.020) is close to FP8's (0.010-0.016) and **6× lower than NVFP4 W4A4** (0.10-0.12). Its top token matches BF16 94% of the time, against 86% for NVFP4. It shows no task loss at all (GSM8K +0.0, MMLU −0.3). On quality per byte, the claim holds: EXL3 beats NVFP4, and every other 4-bit format here.
2. **But NVFP4 wins when many users share the GPU.** At 32 users NVFP4 W4A4 serves 990-1,100 tok/s; EXL3 720. Its time to the first token is also 2.4× longer (79 vs 33 ms). EXL3 decodes its trellis in the matmul kernel, which is cheap when one user's matmul is memory-bound (lesson 16) and costly when the batch makes it compute-bound. NVFP4 W4A4 runs on the FP4 tensor cores (lessons 12-13), so its cost per extra user is the lowest. That's the real answer to "best quant for Blackwell": **for one user, EXL3; for serving many, NVFP4**.
3. **EXL3 at 4.5 bpw is slower than at 4.0** (38.7 vs 44.5 tok/s) despite only 7% more bytes. The extra half bit is spent as 5-bit layers among 4-bit ones (the conversion log shows `bpw: 5.00` layers), and the 5-bit kernel path is most likely slower; we didn't profile it. More bits bought KL 0.020 → 0.013, which no task score can see.
4. **Fair comparison: EXL3 is weights-only.** Its activations stay 16-bit. Against the other weights-only 4-bit formats it still wins clearly: KL 0.020 vs 0.066 (NVFP4A16) and 0.072 (GPTQ). Against W4A4 it gets the extra advantage that lesson 20 measured: rounding activations to 4 bits is about half of W4A4's damage.
5. **How you round matters more than the format.** GPTQ halves INT4's KL vs plain rounding (0.127 → 0.072) at the same size and speed. AWQ lowers NVFP4's by 13%, and our lesson 20 FP8 mix by 17%. EXL3's error-minimizing allocation is the same idea pushed furthest. Plain round-to-nearest is the worst row of every format.
6. **NVIDIA's own NVFP4 checkpoint has the largest MMLU loss of any working row** (−3.8 ± 1.8). The same tool (ModelOpt) with its default recipe on our calibration data gives −2.0 ± 1.8, and with AWQ −0.7 ± 1.9. Most NVFP4 W4A4 rows lose a real 2-4 MMLU points; only the AWQ one and lesson 18's (−1.8 ± 1.8) can't be told apart from BF16. A checkpoint's brand doesn't certify it; measure. Note one difference that only shows up in its `hf_quant_config.json`: NVIDIA's checkpoint also sets `kv_cache_quant_algo: FP8`, so vLLM runs it with an **FP8 KV cache** (`kv_cache_dtype=fp8_e4m3` in its log), while every other row here keeps a BF16 KV cache. Part of its extra quality loss, and its extra throughput at 32 users (1,100 vs ~1,000 tok/s: half the KV bytes per user, lesson 26), come from that, not from the weights.
7. **FP8 is free and faster than you'd think.** All three FP8 variants are within noise of BF16 on every task, and run 1.65-1.85× faster for one user and 1.7× for 32. If 9.4 GB fits, it's the safe default. Dynamic per-token activation scales (llm-compressor) give the lowest KL; static per-tensor ones (ModelOpt) decode fastest.
8. **Perplexity barely separates anything** (10.19-10.70 across all working rows), while KL spans 0.010-0.127, a 12× range. That's lesson 19's argument for KL, now on 15 models.

## 3. Cost

Making each checkpoint ([quant_*.json](results/), lessons 17-18):

| Format | Time to make | Needs data? |
|---|---|---|
| FP8 dynamic, INT4 RTN, NVFP4A16, MXFP4 | 2-4 s | no |
| NVFP4 W4A4 (ModelOpt / llm-compressor) | 1.6 / 11 min | yes (activation scale) |
| NVFP4 + AWQ (ModelOpt) | 23 min | yes |
| INT4 GPTQ | 29 min | yes |
| **EXL3 4.0 / 4.5 bpw** | **40 / 42 min** | yes (bundled calibration set) |

Scoring each one with the harness takes 4-8 minutes ([cost.md](results/eval/cost.md)). EXL3 loads in 4 s against vLLM's 80-130 s, because vLLM compiles and captures CUDA graphs at startup, but its MMLU pass is 3-7× slower: our worker runs the 1,140 one-token prompts one at a time through exllamav3's forward, where vLLM batches them.

## 4. What didn't work

- **MXFP4 (W4A4 and weights-only):** llm-compressor writes both in seconds, but vLLM 0.23 refuses to load them on GB10: `mm_fp4 does not support backend 'cute-dsl' with capability 121`. vLLM sends dense MXFP4 layers to a FlashInfer CuTe-DSL kernel built for datacenter Blackwell (`sm_100`). The hardware isn't the problem: lessons 09 and 13 ran MXFP4 natively on these tensor cores (Triton `tl.dot_scaled`, CUTLASS). It's the kind of `sm_121` software gap PLAN.md lists under known risks. Section 5 explains why you should still know the format.
- **own-imatrix-a16** (lesson 20's weights-only importance-weighted NVFP4) loads and produces nonsense in vLLM (KL 2.0). It's left out of the plot; lesson 20 section E has the investigation.

## 5. MXFP4: why it matters even though it lost here

MXFP4 is the **open** 4-bit format: part of the OCP Microscaling (MX) specification, which AMD, Arm, Intel, Meta, Microsoft, NVIDIA and Qualcomm agreed on. NVFP4 is NVIDIA's own variant of the same idea. You'll meet MXFP4 outside this course for three reasons:

1. **Models ship in it.** OpenAI's gpt-oss models (20B and 120B, 2025) store their MoE expert weights in MXFP4, which is how the 120B model fits on a single 80 GB GPU. Running gpt-oss means running MXFP4, whatever your GPU.
2. **Datacenter hardware runs it natively.** Datacenter Blackwell (B200, GB200, `sm_100`) has block-scaled tensor-core instructions for both MXFP4 and NVFP4, and vLLM's MXFP4 kernels target exactly those chips. AMD's MI355X supports MX formats too. A recipe in MXFP4 moves between vendors; one in NVFP4 stays on NVIDIA.
3. **It's the baseline NVFP4 improves on**, and seeing why is the clearest way to understand both formats.

The two formats side by side (lesson 15):

| | MXFP4 | NVFP4 |
|---|---|---|
| element | FP4 E2M1 (±0, 0.5, 1, 1.5, 2, 3, 4, 6) | same |
| block size | 32 values | **16** values |
| block scale | E8M0: a power of two only | **FP8 E4M3**: 3 mantissa bits |
| extra scale | none | FP32 per tensor |
| bits per weight | 4.25 | 4.5 |
| weight error, real Qwen3-8B tensors (lesson 15) | 11.8% | 9.5% |
| KL vs BF16, whole model, weights only (lesson 20 simulation) | 0.143 | 0.065 |

**Why MXFP4 is 2.2× worse here.** A power-of-two scale puts a block's largest value somewhere between 4 and 8 on the FP4 grid (lesson 15's `mx_quantize`: scale = 2^(⌊log₂ max⌋ − 2)), but the grid ends at 6. Blocks whose largest value lands above 6 get clipped; blocks whose largest value lands near 4 leave the top of the grid unused. With 32 values per block, one outlier also coarsens the grid for 31 neighbours instead of 15. NVFP4 fixes both: smaller blocks and an FP8 scale that lands close to the ideal. It pays 0.25 bit per weight for that.

**What to take away for real deployments:**
- On NVIDIA Blackwell, for your *own* quantized models: NVFP4 is the more accurate choice at almost the same size (lessons 20-21).
- For a model *published* in MXFP4 (gpt-oss): run it as shipped. Its weights were trained or calibrated for MXFP4, so re-quantizing them to anything else only adds error.
- For hardware from several vendors (NVIDIA + AMD): MXFP4 is the common denominator.
- Moving to datacenter Blackwell, expect both formats to run at full FP4 speed. The difference is accuracy, not speed.

Whether vLLM on GB10 can run gpt-oss's MXFP4 experts (a different code path, MoE kernels, from the dense layers that failed above) is a good follow-up: `vllm serve openai/gpt-oss-20b`, then score it with lesson 19's harness.

## Go deeper

- **Bigger models change the picture.** Lesson 16's maths: the larger the model, the more decode is pure weight reading, and the more a format's byte count dominates. The real target of this course is Qwen3.6-35B-A3B (MoE), where NVIDIA, RedHat and Mia's AI Lab all publish checkpoints; the harness takes any of them with one line in [models.json](models.json).
- **EXL3 knobs:** `-b` takes any rate (try 3.0 or 3.5 bpw to see where EXL3's quality finally drops below NVFP4's), `-hq` raises sensitive layers, `--recipe` sets bits per tensor by hand (lesson 20's mixed precision, EXL3 style).
- **Serving engines:** lesson 25 compares vLLM, SGLang, TensorRT-LLM and llama.cpp (GGUF Q4_K_M, another format worth adding to this table) on the same hardware.
