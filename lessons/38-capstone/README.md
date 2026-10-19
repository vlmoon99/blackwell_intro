# 38 · Capstone: the biggest model on the Sparks

**Goal:** put the course together on the model it was aiming at from the start (PLAN.md): **Qwen3.6-35B-A3B**, a 35 B-parameter mixture-of-experts with ~3 B active per token, in NVIDIA's NVFP4 checkpoint. Serve it on one Spark and across two (lesson 36), score it with the tasks from lesson 19, and compare it with the 8 B model the whole of Part 7 was built on.

```bash
bash lessons/38-capstone/run.sh        # 8B BF16 on 1 Spark, the MoE on 1 Spark and on 2 (TP=2): ~45 min
```

[run.sh](run.sh) reuses lesson 36's launcher and, while each server is up, runs [eval_api.py](eval_api.py): lesson 19's GSM8K (500) and MMLU (1,140) through the OpenAI-compatible API. Lesson 19's harness drives vLLM directly inside one container and can't reach a model split over two machines; a client that only talks HTTP works with any engine and any number of Sparks behind it. It also saves top-20 prompt logprobs on 16 × 1,024 wikitext tokens to compare two servers of the *same* model. Speeds come from lesson 36's runs of the same configurations.

## 1. The model

| | Qwen3-8B (Parts 7-9) | Qwen3.6-35B-A3B NVFP4 |
|---|---|---|
| Parameters | 8.2 B, all used for every token | 35 B total, **~3 B active** (8 of 256 experts per layer) |
| Layers | 36 attention | 40: 30 linear-attention (gated delta-net) + 10 full attention |
| Checkpoint | 16.4 GB BF16 | **22 GB**: routed experts, shared experts **and `lm_head`** in NVFP4 weight-only (W4A16); all attention and linear-attention projections FP8; **FP8 KV cache** (`hf_quant_config.json`: `MIXED_PRECISION`) |
| Fits on one Spark? | yes | yes: 20.4 GiB of weights in vLLM, 823k tokens of KV cache at `--gpu-memory-utilization 0.45` |

NVIDIA's recipe is lesson 20's idea at scale: the experts, which are most of the bytes but each sees only a few tokens, go to 4 bits (weights only, so no activation rounding, lesson 20 D). The attention-like layers, which every token passes through, stay at 8. Unlike every 8B checkpoint in lesson 21, even `lm_head` is 4-bit here: with a 248k vocabulary it's 1 GB in BF16, a big share of the ~3 B active parameters' bytes (lesson 17).

## 2. Results

Tables: [capstone.md](results/capstone.md), [tp_kl.md](results/tp_kl.md); raw per model: `results/raw/*.quality.json` (the prompt logprobs, ~9 MB per model, stay in the gitignored `build/`).

| Model | Setup | Weights | GSM8K | MMLU | tok/s, 1 user | tok/s, 32 users |
|---|---|---|---|---|---|---|
| Qwen3-8B BF16 | 1 Spark | 16.4 GB | 93.8 ± 2.1 | 70.2 ± 2.7 | 13.7 | 409 |
| **Qwen3.6-35B-A3B NVFP4** | 1 Spark | 22 GB | **96.0 ± 1.7** | **83.8 ± 2.1** | **77.8** | 493 |
| Qwen3.6-35B-A3B NVFP4 | 2 Sparks, TP=2 | 22 GB | 96.2 ± 1.7 | 84.1 ± 2.1 | 109 (lesson 36) | 755 (lesson 36); 674 on the GSM8K run* |

\* The quality runs were made while the 2-Spark server started in only 2 of 8 attempts; the speed columns came later, after the boot fix in lesson 35. The GSM8K run's 674 tok/s comes from a different workload than lesson 36's benchmark (GSM8K questions and answers instead of a fixed ~589-token prompt and 256 new tokens).

Paired against the 8B on the same questions: GSM8K **+2.2 ± 2.0**, MMLU **+13.6 ± 2.5** points (one Spark).

The GSM8K pass doubles as a throughput test: 500 questions, 32 requests in flight, ~175k generated tokens. It took **394 s on one Spark and 261 s on two** (TP=2): 444 vs 674 tok/s, **1.5×**.

Same model, one Spark vs two ([tp_kl.md](results/tp_kl.md)): over 16,368 positions, KL **0.010** (top-20 approximation), the same top token at **95.7%** of positions. Both setups score the same on both tasks.

### What you're seeing

1. **The bigger model wins on every axis that matters here.** 4.3× the parameters, 1.3× the bytes, and it beats the 8B by 13.6 MMLU points and 2.2 GSM8K points, while decoding **5.7× faster for one user** (77.8 vs 13.7 tok/s). Lesson 16's rule explains the speed: a token reads only the ~3 B active parameters, mostly in 4 bits: roughly 2-3 GB per token instead of the 8B's 15 GB (77.8 tok/s × ~2.5 GB ≈ 195 GB/s, 75% of the 261 GB/s bound). Knowledge scales with total parameters, speed with active bytes; an NVFP4 MoE gets both.
2. **That makes it a one-Spark model.** It loads in 20 GB with room for 823k tokens of KV cache (its FP8 KV cache helps, lesson 26). Two Sparks add **throughput for many users (1.5× at 32)**, not quality, and not much single-user speed: a decode step on one Spark is already only ~13 ms, so TP=2's ~80 small all-reduces per token (lesson 36) take a big bite out of what halving the work saves.
3. **Splitting a model changes its numbers slightly, not its answers.** TP=2 adds up partial results in a different order, so logits differ in the last bits: KL 0.010 and 4% of top tokens changed, about the size of FP8 vs BF16 in lesson 21. Task scores are identical within noise (+0.2 and +0.3 points). Don't expect bit-identical outputs from a model served a different way.
4. **The 8B scores 70.2 MMLU here and 71.1 in lesson 19:** 46 questions have no answer letter among the API's top 20 tokens (the API's limit) and count as wrong; lesson 19 looked at the top 100. Same model, same questions: the scoring rule moved it by a point. Compare models only under one rule, as this table does.
5. **One scoring bug, caught by a sanity check.** The first run gave the 8B 29% on MMLU (chance is 25%). The top-20 list contains both `"A"` and `" A"`, and our scorer kept whichever came last (the lower logprob). An impossible-looking number is a bug until proven otherwise; [eval_api.py](eval_api.py) now keeps the higher of the two.

## 3. Our own recipe vs NVIDIA's, measured against the original

Lesson 20's lesson at 35B scale: the experts hold almost all the bytes, the attention layers see every token. So our recipe ([quantize_own.py](quantize_own.py), ModelOpt): **experts and shared experts NVFP4 weights-only, everything else (attention, linear attention, router, vision, `lm_head`) left in BF16**, KV cache BF16. NVIDIA's keeps attention in FP8 and quantizes `lm_head` too.

    bash lessons/38-capstone/quantize_own.sh                       # on the Spark with the BF16 model (~10 min)
    NOBENCH= bash lessons/38-capstone/run.sh own-tp1 bf16-tp2      # score + speed, ours and the original

The original BF16 model (72 GB) is served across both Sparks (TP=2): it is the reference that both 4-bit checkpoints are measured against, the KL that section 2 could not compute.

| Model | Setup | Weights | GSM8K | MMLU | KL vs BF16 | Top-1 agree | tok/s, 1 user | tok/s, 32 users |
|---|---|---|---|---|---|---|---|---|
| BF16 original | 2 Sparks, TP=2 | 71.9 GB | 95.6 ± 1.8 | 84.5 ± 2.1 | 0 | 100% | 50.4 | 436 |
| NVFP4 (NVIDIA) | 1 Spark | 22.0 GB | 96.0 ± 1.7 | 83.8 ± 2.1 | 0.041 | 90.3% | **77.8** | 493 |
| **NVFP4 (ours)** | 1 Spark | 23.7 GB | 95.4 ± 1.8 | 84.1 ± 2.1 | **0.025** | **93.1%** | 39.6 | 462 |
| NVFP4 + FP8 attention ([extra](../../extras/38-middle-recipe/)) | 1 Spark | 22.5 GB | 96.0 ± 1.7 | 84.0 ± 2.1 | 0.030 | 92.2% | 61.2 | 520 |
| + NVFP4 `lm_head` ([extra, section 5](../../extras/38-middle-recipe/#5-the-last-step-lm_head-in-nvfp4)) | 1 Spark | 21.7 GB | 95.4 ± 1.8 | 84.1 ± 2.1 | 0.040 | 90.6% | **79.3** | 506 |
| + FP8 `lm_head` ([extra, section 6](../../extras/38-middle-recipe/#6-lm_head-in-fp8-the-sweet-spot)) | 1 Spark | 21.9 GB | 95.2 ± 1.9 | 84.0 ± 2.1 | 0.032 | 91.9% | 74.4 | **526** |

Tables: [capstone.md](results/capstone.md), [vs_bf16_kl.md](results/vs_bf16_kl.md), quantization stats: [quant_own.json](results/quant_own.json).

### What you're seeing

1. **Ours drifts 37% less from the original** (KL 0.025 vs 0.041, top-1 agreement 93% vs 90%), for 1.7 GB more. Keeping attention in BF16 is exactly what lesson 20 predicted: the layers every token passes through are the expensive ones to round.
2. **The tasks can't tell the three apart.** GSM8K and MMLU differ by less than their ±2 points of noise, BF16 included. On a strong model, task accuracy is a blunt instrument; KL sees the difference (lesson 19).
3. **But ours is half as fast for one user** (39.6 vs 77.8 tok/s). Both checkpoints store the routed experts the same way (NVFP4 weights-only, and vLLM runs both with the same Marlin kernel), so the experts are not the difference. The bytes every token reads in full are: our attention and linear-attention weights are BF16, 2× the bytes of NVIDIA's FP8, and our `lm_head` is BF16 too (1.02 GB vs 0.29 GB). Adding those up predicts the gap: see [extras/38-middle-recipe](../../extras/38-middle-recipe/), which also measures the middle row above (FP8 attention: 61 tok/s, KL 0.030). At 32 users the gap is small (462 vs 493): there the work is compute-bound and shared across the batch.
4. **The BF16 original on two Sparks is slower than 4-bit on one** (50 vs 78 tok/s for one user): 4-bit needs 4× fewer bytes per token, more than two machines' bandwidth makes up for (lesson 36's TP=2 gain was 1.4×).
5. **Practical choice:** NVIDIA's checkpoint for speed (chat, one user at a time), ours when output must stay closest to the original (evaluation, distillation targets, long agent runs where small drifts compound). The middle recipe (attention FP8, `lm_head` BF16) sits in between on both: KL 0.030, 61 tok/s, and the best 32-user throughput. Adding a 4-bit `lm_head` to it reproduces NVIDIA's checkpoint in both speed (79 tok/s) and drift (KL 0.040): the 4-bit `lm_head` explains nearly all of NVIDIA's extra drift, and the FP8 KV cache adds almost none at short contexts. **With `lm_head` in FP8 instead, the drift barely moves (KL 0.032) at 96% of NVIDIA's speed (74 tok/s): the best balance we measured.**

**Getting it to load at all** took a detour worth knowing: `from_pretrained` needed about twice the model's 67 GiB on GB10's shared memory, and `earlyoom` killed it at 59%. The checkpoint already stores the experts stacked the way the model holds them, so `load_lean()` builds the model on the GPU once and copies tensors in one by one: 32 s, 65 GiB, no spike. And ModelOpt needs `experts_implementation="eager"`, or it silently leaves all 256 experts in BF16 (the script asserts 20,600 per-expert quantizers).

## Go deeper

- **A middle recipe:** done in [extras/38-middle-recipe](../../extras/38-middle-recipe/), including the steps after it: `lm_head` NVFP4 (NVIDIA's speed and drift) and `lm_head` FP8 (KL 0.032 at 74 tok/s, the sweet spot).
- **A model that needs both Sparks:** 2 × 128 GB holds ~120 B parameters in NVFP4 with room for a KV cache. Lesson 36's finding says to start with PP=2 there (one activation transfer per token per stage boundary), and to expect throughput, not single-user speed, from the second Spark.
