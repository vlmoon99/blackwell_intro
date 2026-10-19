# 17 · NVIDIA ModelOpt: FP8 and NVFP4 checkpoints

**Goal:** quantize a real model (Qwen3-8B) with NVIDIA's own tool, look inside the checkpoint it writes, load it in vLLM and check that it still talks and how much faster it decodes. Three recipes: **FP8**, **NVFP4** and **NVFP4 + AWQ**.

```bash
bash lessons/17-modelopt/quantize.sh              # all three (~45 min, AWQ is most of it)
bash lessons/17-modelopt/quantize.sh nvfp4        # just one
```

Needs Docker with GPU access and a vLLM image built for GB10 (`VLLM_IMAGE`, default `vllm-node:latest`). The [Dockerfile](Dockerfile) adds `nvidia-modelopt` to that image *without* changing its PyTorch, so quantizing and serving use the same build. Checkpoints go to `models/` (gitignored).

## 1. The whole ModelOpt flow is three calls

```python
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda")
model = mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, forward_loop)   # 1. insert quantizers + calibrate
# 2. the model now *simulates* NVFP4 in BF16 ("fake quant"): you can generate() to test it
export_hf_checkpoint(model, export_dir=out)                         # 3. write real 4-bit weights + scales
```

`forward_loop` just runs calibration text through the model (512 CNN/DailyMail articles × 512 tokens, what ModelOpt's examples use). While it runs, each quantizer records the largest value it sees (`amax`). Weights don't need data for that, but **activations** do: NVFP4 and FP8 here quantize the activations too (W4A4 and W8A8), and their per-tensor scale comes from those recorded ranges (→ 06.08).

| Config | Weights | Activations | What calibration does |
|---|---|---|---|
| `FP8_DEFAULT_CFG` | FP8 E4M3, one scale per tensor | FP8 E4M3, one static scale per tensor | max of each activation tensor |
| `NVFP4_DEFAULT_CFG` | FP4 E2M1, FP8 scale per 16 + FP32 global | same format, block scales computed on the fly | global activation scale |
| `NVFP4_AWQ_LITE_CFG` | as NVFP4, after AWQ scaling | as NVFP4 | also searches one scale per input channel (AWQ) |

**AWQ** (activation-aware weight quantization): a few input channels carry large activations, so errors in their weights hurt the most. AWQ multiplies those weight columns by `s > 1` before quantizing (they get relatively finer steps) and divides the activations by `s`, which is folded into the previous layer. The product `W·x` is unchanged; only the rounding error moves to where it matters less. "Lite" tries a grid of `s = act_mean^α` per layer and keeps the α with the smallest output error.

## 2. Measured

Full tables: [summary.md](results/summary.md), raw: `results/quant_*.json`, `results/sanity_*.json`.

| Format | Calibrate | Export | Peak GPU memory | Quantized linears | Checkpoint | vs BF16 (16.4 GB) |
|---|---|---|---|---|---|---|
| FP8 | 98 s | 69 s | 18.3 GB | 252 / 253 | 9.44 GB | 1.7× smaller |
| NVFP4 | 97 s | 42 s | 18.3 GB | 252 / 253 | 6.40 GB | 2.6× smaller |
| NVFP4 + AWQ | **1,390 s** | 58 s | 18.3 GB | 252 / 253 | 6.40 GB | 2.6× smaller |

vLLM, one stream, 256 tokens, greedy (median of 3):

| Model | Decode tok/s | × BF16 | Predicted × (bytes read per token) |
|---|---|---|---|
| BF16 | 14.4 | 1.00 | 1.00 |
| FP8 | 26.8 | **1.86** | 1.84 |
| NVFP4 | 40.6 | **2.82** | 2.96 |
| NVFP4 + AWQ (as exported) | **refused by vLLM** | - | - |
| NVFP4 + AWQ, `o_proj` swapped (section 4) | 39.8 | 2.76 | 2.96 |

### What you're seeing

1. **The checkpoint is not 4× smaller, and that's the embeddings.** 252 of 253 linears are quantized; the one left is `lm_head`, and `embed_tokens` is not a linear at all. Both are `151,936 × 4,096` BF16 matrices, 1.24 GB each, so 2.5 GB of every checkpoint stays BF16 (ModelOpt lists them in `exclude_modules`). 3.9 GB of NVFP4 linears + 2.5 GB = 6.4 GB.
2. **The speed-up follows the bytes read per token, again.** Lesson 16 measured 4.1× on the linear layers alone. A real token also reads `lm_head` (1.24 GB, BF16 in every checkpoint), but only *one row* of `embed_tokens`. So BF16 reads ~15.1 GB per token and NVFP4 ~5.1 GB: predicted 2.96×, measured 2.82×. FP8 lands almost exactly on its prediction. This is why some recipes quantize `lm_head` too: on small models it's a large share of the bytes.
3. **AWQ costs 14× the calibration time** (23 minutes vs 1.6) for the same file size, and vLLM won't load what it exports (section 4). Whether it buys accuracy is a question lesson 19 answers with numbers, not with three prompts.
4. **Three prompts prove nothing about quality.** BF16, NVFP4 and NVFP4 + AWQ all answer the train question correctly (155 minutes); FP8 says 160 ("14:10 to 15:10 is 60 minutes, 15:10 to 16:45 is 100 minutes"). That doesn't mean FP8 is worse than NVFP4: one greedy answer flips on a tiny change in one logit. Lesson 19 measures KL divergence over 130k tokens and accuracy on hundreds of questions, with error bars. All answers: [answers.md](results/answers.md).
5. **Memory is not the problem on a Spark.** Calibration peaks at 18.3 GB: the BF16 model (16.4 GB) plus activations of one batch. A 70B model in BF16 (140 GB) would not fit in 128 GB, which is why big-model recipes calibrate layer by layer (lesson 18 shows llm-compressor doing that).

## 3. What's inside an NVFP4 checkpoint

One layer, `model.layers.0.mlp.down_proj` (BF16 shape `[4096, 12288]`):

```
weight          U8      [4096, 6144]   two FP4 values per byte (low nibble first, lesson 15)
weight_scale    F8_E4M3 [4096, 768]    one scale per 16 values: 12288 / 16 = 768
weight_scale_2  F32     []             the per-tensor global scale
input_scale     F32     []             the activation global scale, from calibration
```

Exactly the format we built by hand in lesson 15. `hf_quant_config.json` tells the engine how to read it (`quant_algo: NVFP4, group_size: 16`), and vLLM picks an FP4 tensor-core GEMM for it. Lesson 18 compares this layout with llm-compressor's for the same format.

## 4. When the engine refuses the checkpoint: NVFP4 + AWQ

vLLM's answer to the AWQ checkpoint ([vllm_error.txt](results/vllm_error.txt)):

```
ModelOpt currently only supports: ['FP8', 'FP8_PER_CHANNEL_PER_TOKEN', 'FP8_PB_WO', 'NVFP4',
'W4A16_NVFP4', 'MXFP8', 'MIXED_PRECISION'] quantizations in vLLM.
```

The checkpoint says `quant_algo: NVFP4_AWQ` and `pre_quant_scale: true`. Looking inside, only **36 tensors** are new: `layers.*.self_attn.o_proj.pre_quant_scale`, one scale per input channel. ModelOpt folded AWQ's `s` into the RMSNorm weights in front of q/k/v and gate/up, so those layers are ordinary NVFP4. It can't do that for `o_proj`: its input is the attention output, and the only place to fold `s` would be `v_proj`'s output rows. Qwen3-8B has 32 query heads sharing 8 KV heads (GQA), so each `v_proj` row feeds 4 heads, and their 4 scales would have to be equal. Measured: they differ by up to **3.6×** in every layer. So the engine would have to multiply the activations by `s` at run time, and vLLM's NVFP4 kernels don't.

[fold_awq.py](fold_awq.py) (`uv run -q --with safetensors lessons/17-modelopt/fold_awq.py`, CPU, ~1 min) tries two fixes and measures each against the original BF16 `o_proj` weight ([fold_awq.json](results/fold_awq.json)):

| `o_proj` weight, relative error vs BF16 | layer 0 | layer 35 |
|---|---|---|
| AWQ weight as stored, **without** `s` | 48.5% | 32.5% |
| AWQ weight × `s` (what the model really computes) | 9.9% | 9.7% |
| 1. fold: AWQ weight × `s`, quantized to NVFP4 again | 12.0% | 12.6% |
| 2. swap: `o_proj` from the plain NVFP4 checkpoint | **9.5%** | **9.5%** |

The first two rows prove the convention: the stored weight alone is far off, and only `W × s` is the real layer. Quantizing that product again rounds twice and costs 2-3 points. Swapping in plain NVFP4's `o_proj` (weights, block scales and its calibrated `input_scale`) is better, so the script writes that as `models/Qwen3-8B-NVFP4-AWQ-folded-modelopt`: AWQ on 216 of 252 linears, plain NVFP4 on the 36 `o_proj`s, `quant_algo: NVFP4`. Whether AWQ is worth it at all is measured in lesson 21.

## Go deeper

- **Other configs:** `mtq.FP8_DEFAULT_CFG` uses static activation scales; ModelOpt also has `W4A8_AWQ_BETA_CFG`, `NVFP4_SVDQUANT_DEFAULT_CFG` and KV-cache quantization (`kv_cache_quant_algo`). Try FP8 KV cache once lesson 25 shows how much of a step the KV cache costs.
- **Calibration data matters for activations:** we used news articles; a chat or code model may see different activation ranges. Lesson 20 builds its own recipe and tests that.
- **Docs:** https://github.com/NVIDIA/TensorRT-Model-Optimizer (examples/llm_ptq).
