# 18 · llm-compressor: GPTQ, RTN, NVFP4 and FP8

**Goal:** quantize Qwen3-8B with the other big open-source tool, **llm-compressor** (vLLM's own, used for most `RedHatAI/*` checkpoints), in five schemes. Run **GPTQ** (06.08) on a real model, see which kernel vLLM picks for each format, and compare the files with ModelOpt's from lesson 17.

```bash
bash lessons/18-llm-compressor/quantize.sh                   # all five schemes (~45 min, GPTQ is most of it)
bash lessons/18-llm-compressor/quantize.sh w4a16_gptq        # just one
BI_MODEL=Qwen/Qwen3-0.6B bash lessons/18-llm-compressor/quantize.sh   # 2-minute dry run on a tiny model
bash lessons/18-llm-compressor/vllm_check.sh                 # load each checkpoint in vLLM, 3 prompts + speed
python3 lessons/18-llm-compressor/summarize.py               # tables
python3 lessons/18-llm-compressor/inspect_layout.py          # what's stored per layer
```

The [Dockerfile](Dockerfile) adds `llmcompressor==0.13.0` to the GB10 vLLM image, pinned to its PyTorch and transformers. Checkpoints go to `models/qwen3-8b-<scheme>/` (gitignored).

## 1. One recipe per scheme

llm-compressor's API is one call, `oneshot(model, recipe, dataset)`. The recipe is a list of *modifiers* ([quantize.py](quantize.py)), and the exact one used is saved next to the checkpoint ([results/recipes/](results/recipes/)):

| Scheme | Weights | Activations | Recipe | Needs data? |
|---|---|---|---|---|
| `w4a16_rtn` | INT4, group 128, BF16 scale | BF16 | `QuantizationModifier(scheme="W4A16")` | no |
| `w4a16_gptq` | INT4, group 128, BF16 scale | BF16 | `GPTQModifier(scheme="W4A16")` | **yes** (Hessians) |
| `nvfp4a16` | NVFP4 | BF16 | `QuantizationModifier(scheme="NVFP4A16")` | no |
| `nvfp4` | NVFP4 | NVFP4 (W4A4) | `QuantizationModifier(scheme="NVFP4")` | yes (activation global scale) |
| `fp8_dynamic` | FP8, one scale per output channel | FP8, one scale per token, computed live | `QuantizationModifier(scheme="FP8_DYNAMIC")` | no |

All skip `lm_head`. Calibration: 512 conversations × 2,048 tokens from `ultrachat_200k`, the set llm-compressor's own examples use.

**GPTQ** (→ 06.08) quantizes one weight column at a time and pushes each column's rounding error onto the columns not yet quantized, weighted by the inverse Hessian `H = XᵀX` of that layer's inputs. RTN just rounds every weight to the nearest step. Same format, same file size, same speed; only *which* rounding is chosen differs. llm-compressor runs it layer by layer (the "sequential pipeline"): calibration data goes through layer 1, its Hessians are built and it's quantized, then the *quantized* layer's outputs feed layer 2. That's why it fits big models: only one layer's Hessians live at a time.

## 2. Measured

Full tables: [quantize.md](results/quantize.md), [vllm.md](results/vllm.md).

| Scheme | Quantize time | Peak GPU memory | Size on disk | vLLM kernel | Decode tok/s (1 stream) | × BF16 |
|---|---|---|---|---|---|---|
| BF16 (original) | - | - | 16.4 GB | cuBLAS | 14.7 | 1.00 |
| W4A16 RTN | 2.5 s | 17.0 GB | **6.08 GB** | `MarlinLinearKernel` | **44.4** | **3.02** |
| W4A16 GPTQ | **1,731 s** | 19.3 GB | **6.08 GB** | `MarlinLinearKernel` | 44.2 | 3.01 |
| NVFP4A16 | 4.0 s | 19.5 GB | 6.41 GB | `MarlinNvFp4LinearKernel` | 41.5 | 2.82 |
| NVFP4 (W4A4) | 682 s | 18.7 GB | 6.41 GB | `FlashInferCutlassNvFp4LinearKernel` | 40.2 | 2.73 |
| FP8 dynamic | 2.7 s | 16.7 GB | 9.45 GB | `CutlassFP8ScaledMMLinearKernel` | 25.9 | 1.76 |

Every checkpoint answered the three sanity prompts correctly ("Canberra", "391", one sentence on tensor cores). That only shows nothing is broken; lesson 19 measures quality.

### What you're seeing

1. **Quantizing without data takes seconds.** RTN, NVFP4A16 and FP8 dynamic only look at the weights: 2.5-4 s for 6.9 B parameters, the rest is loading and saving. GPTQ takes **29 minutes**: 36 layers × 7 linears, each with a 4096² or 12288² Hessian built from up to 1 M calibration tokens (512 conversations, cut at 2,048) and inverted. NVFP4 W4A4 needs data only for one number per layer (the activation global scale), but it still runs all the calibration data through the same 37-stage layer-by-layer pipeline: 11 minutes.
2. **INT4 g128 is the smallest 4-bit format**: 4 bits + one BF16 scale per 128 weights = 4.125 bits per weight, vs NVFP4's 4 + 8/16 = 4.5. On 6.9 B weights that's 0.33 GB, exactly the 6.08 vs 6.41 GB difference.
3. **At batch 1, weight-only wins again** (lesson 16, point 5): W4A16 through Marlin runs 44.4 tok/s, NVFP4 W4A4 through the FP4 tensor cores 40.2. Same bytes ± 8%, and Marlin skips quantizing the activations. W4A4 pays off at large batches and long prompts (prefill), where the maths matters; lesson 21 measures throughput at 8 and 32 users.
4. **vLLM picks a different kernel for each format**, and that choice sets the speed as much as the format does. Marlin (INT4 and FP4 weight-only) decodes the 4-bit weights in registers, like our fused Triton GEMV in lesson 16. NVFP4 W4A4 runs on CUTLASS through FlashInfer, on the block-scaled FP4 MMA of lessons 12-13.
5. **"Your GPU does not have native support for FP4"** is what vLLM prints for NVFP4A16 on GB10 ([vllm_kernels_nvfp4a16.txt](results/vllm_kernels_nvfp4a16.txt)). It's wrong: GB10 has FP4 tensor cores, and the W4A4 checkpoint uses them. The message comes from a capability check that routes *weight-only* FP4 to Marlin. Log lines are hints, not facts; measure.
6. **FP8 dynamic is ~3% slower than ModelOpt's static FP8** (25.9 vs 26.8 tok/s, lesson 17): it computes a fresh scale for every token's activations, an extra reduction per layer. In exchange it needs no calibration data and can't be caught out by an activation range it never saw.
7. **GPTQ and RTN give the same speed** (44.2 vs 44.4): same bytes, same kernel. GPTQ's 29 minutes can only pay off in accuracy. Lesson 21 checks if they do.

## 3. Same format, two file layouts

One layer, `model.layers.0.mlp.down_proj` (BF16: `[4096, 12288]`). Full table: [layout.md](results/layout.md).

| | llm-compressor | ModelOpt (lesson 17) |
|---|---|---|
| NVFP4 values | `weight_packed` U8 `[4096, 6144]` | `weight` U8 `[4096, 6144]` |
| NVFP4 block scales | `weight_scale` F8_E4M3 `[4096, 768]` | `weight_scale` F8_E4M3 `[4096, 768]` |
| NVFP4 global scale | `weight_global_scale` = **3136.0** | `weight_scale_2` = **0.000320** |
| activation global scale | `input_global_scale` = 226.0 | `input_scale` = 0.00484 |
| INT4 GPTQ | `weight_packed` I32 `[4096, 1536]` (8 values per int32) + `weight_scale` BF16 `[4096, 96]` | - |
| FP8 | `weight` + `weight_scale` BF16 `[4096, 1]` (per channel) | `weight` + `weight_scale` F32 `[]` (per tensor) + `input_scale` |

The bytes are the same format; the bookkeeping isn't. Note the global scales: 3136.0 × 0.000320 = **1.003**. llm-compressor stores the *multiplier* that maps the tensor into FP4 × FP8 range (`448 × 6 / amax`), ModelOpt stores its inverse. The activation scales differ by 9% (226 × 0.00484 = 1.09) because the two tools calibrated on different text (chat vs news). An engine has to know which convention a checkpoint uses: that's what `quant_method: compressed-tensors` vs `quant_method: modelopt` in `config.json` tells vLLM.

## Go deeper

- **GPTQ knobs** (in [the saved recipe](results/recipes/w4a16_gptq.yaml)): `dampening_frac: 0.01` adds 1% of the mean diagonal to `H` so it can be inverted; `actorder: static` quantizes columns in order of decreasing Hessian diagonal (most important first) while keeping the stored group layout; `block_size: 128` columns are processed per step.
- **Bigger models:** the sequential pipeline (the "(9/37) Calibrating" lines in the log: 36 layers + the head) only needs one layer's activations and Hessians at a time, so the model itself can sit in CPU memory. On a Spark the 128 GB is shared anyway, so a 30B BF16 model (60 GB) still loads whole.
- **More recipes:** `AWQModifier` (the AWQ of lesson 17; llm-compressor folds its scales into earlier layers before export, so check that its checkpoint needs no runtime scale before you trust it), `SmoothQuantModifier` for W8A8 INT8, and mixing schemes per layer with `config_groups`. Lesson 20 builds its own recipe.
- **Docs:** https://github.com/vllm-project/llm-compressor (examples/quantization_w4a16, quantization_w4a4_fp4).
