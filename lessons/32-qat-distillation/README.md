# 32 · Recover quantization loss: QAT and distillation

**Goal:** lessons 19-21 measured what NVFP4 W4A4 costs Qwen3-8B: KL ~0.11 vs BF16 and 2-4 MMLU points. Lesson 20 tried to cut that by choosing the rounding better and got 5-17%. This lesson attacks it from the other side: **change the weights so they survive the rounding**. Train a small LoRA update *through* the NVFP4 rounding, merge it into the weights, quantize with exactly the same recipe as before, and measure again.

```bash
bash lessons/32-qat-distillation/run.sh        # data, 2 trainings, export, evaluation: ~2.3 h on one GB10
# step by step:
uv run -q --with transformers lessons/32-qat-distillation/data.py                              # C4 text, 8 M tokens
uv run -q --with transformers --with safetensors lessons/32-qat-distillation/qat.py --mode distill
bash lessons/32-qat-distillation/quantize.sh models/qwen3-8b-distill-merged                    # real NVFP4
uv run -q lessons/19-eval-harness/eval.py --config lessons/32-qat-distillation/eval.json --out lessons/32-qat-distillation/results/eval
uv run -q lessons/32-qat-distillation/report.py
```

## 1. Training through the rounding

Every linear in the 36 decoder layers becomes ([qat.py](qat.py)):

```
y = fq(x) · fq(W + s·B·A)ᵀ        W frozen BF16 · B·A a rank-16 LoRA update · fq = fake NVFP4 (lesson 31)
```

- **Forward:** exactly the numbers a W4A4 NVFP4 checkpoint computes: weights *and* activations rounded to NVFP4.
- **Backward: straight-through.** Rounding has zero gradient almost everywhere, so we pretend it isn't there: `w + (fq(w) − w).detach()` has the *value* of `fq(w)` and the *gradient* of `w` (lesson 31's `nvfp4-fwd`). The gradient still sees the rounded forward pass, which is what the training adapts to.
- **Only B·A trains:** 16 × (in + out) numbers per layer, ~0.5% of the model. `B` starts at zero, so step 0 *is* plain round-to-nearest NVFP4 (the lesson 18 baseline).
- After training, `W + s·B·A` is merged into ordinary BF16 weights (checked: the merged model's logits equal the wrapper's exactly, max difference 0.0) and [quantize.sh](quantize.sh) quantizes it with lesson 18's image and recipe (NVFP4, scale = block max / 6, 512 × 2,048 ultrachat tokens for the activation scales). The baseline `llmc-nvfp4` went through the identical export, so any difference comes from the training.

## 2. Two losses

| | QAT | Distillation |
|---|---|---|
| Loss | cross-entropy on the next token of the text | **KL(P_BF16 ‖ Q_quantized)** over the full vocabulary, at every position |
| Teaches the student to… | predict the text | **behave like the original model** |
| Teacher | none | the same weights with fq and LoRA switched off (no second copy in memory) |
| Signal per token | 1 number (the right token's probability) | 151,936 numbers (the whole distribution) |

Distillation optimizes *exactly* the quantity lessons 19-21 report, and its target is the original model, not the text. So it can't drift towards the training data's style. QAT can, which is why the harness also measures the merged BF16 models (`*-merged-bf16` rows): how far did the weights themselves move?

**Data** ([data.py](data.py)): 8 M tokens of C4 (web text), one public shard downloaded with the standard library. It's a different domain from the wikitext the KL is measured on: getting closer on wikitext can't come from training on wikitext.

## 3. Smoke test: does it learn at all? (Qwen3-0.6B)

A plumbing check before the real run, kept because it's cheap to reproduce: 40 steps × 4,096 tokens of distillation on the *0.6B* model (164k tokens, 3 minutes on a shared GPU), measured by `qat.py`'s built-in check: exact KL on lesson 20's held-out "check" wikitext tokens and next-token loss on 64 held-out C4 rows, both with the student in fake W4A4.

| Step | KL vs BF16 (wikitext) | C4 loss gap to BF16 |
|---|---|---|
| 0 (plain NVFP4) | 0.364 | 0.221 |
| 20 | 0.276 | 0.132 |
| 40 | **0.256 (−30%)** | **0.095 (−57%)** |

The small model suffers far more from W4A4 than the 8B (KL 0.36 vs ~0.11; small models have fewer parameters to average errors over), and 164k tokens already recover a third of it.

## 4. Qwen3-8B, real checkpoints

200 steps × 4,096 tokens (0.8 M tokens of C4) per mode, rank 16, lr 1e-4 with warmup and cosine decay, gradient checkpointing, one seed. Then each merged model went through lesson 18's NVFP4 export and the lesson 19 harness.

### Training ([training.md](results/training.md))

![training](results/training.png)

| Run | Time | Tokens/s | Peak memory | KL vs BF16, fake W4A4 (wikitext) | C4 loss gap to BF16 |
|---|---|---|---|---|---|
| QAT (next-token loss) | 39 min | 348 | 38.3 GB | 0.118 → **0.265** | +0.046 → **−0.170** |
| Distillation (KL to BF16) | 44 min | 312 | 38.3 GB | 0.118 → **0.095** | +0.046 → +0.017 |

Already here the two runs split. QAT's student ends up predicting C4 *better than the original BF16 model* (its loss is 0.17 below), while moving more than twice as far away from that model. Distillation closes most of the C4 gap and lowers KL, as asked. The merge was exact for both (max logit difference 0.0).

### The real NVFP4 checkpoints ([summary.md](results/summary.md), [eval/](results/eval/comparison.md))

| Model | KL vs BF16 | top-1 agree | Perplexity (wikitext) | GSM8K | MMLU | MMLU vs BF16 (paired) |
|---|---|---|---|---|---|---|
| BF16 original | ref | | 10.19 | 94.0 | 71.1 | |
| llmc-nvfp4 (baseline: no training) | 0.116 | 86.2% | 10.58 | 93.8 | 69.4 | −1.8 ± 1.8 |
| **QAT → NVFP4** | **0.243** (2.1×) | 82.1% | **8.52** | 93.2 | 68.7 | −2.5 ± 1.8 |
| **distillation → NVFP4** | **0.098 (−16%)** | 87.3% | 10.13 | 93.2 | 69.5 | −1.7 ± 1.9 |
| QAT merged, BF16 (not quantized) | 0.203 | 85.2% | 8.12 | | 72.2 | +1.1 ± 1.5 |
| distillation merged, BF16 (not quantized) | 0.025 | 93.3% | 9.70 | | 72.1 | +1.0 ± 1.2 |

Same speed for all NVFP4 rows (38.6-39.1 tok/s single user, ~1,000 tok/s at 32 users): same format, same bytes.

### What you're seeing

1. **Lower perplexity is not the same as closer to the original.** QAT's checkpoint has the *best* wikitext perplexity in the table, 8.52, better than BF16's own 10.19, and the *worst* KL, 0.243, twice the untrained baseline. Next-token training on web text pulled the model towards predicting plain text well: it became a better text predictor and a different model. Lesson 30's LoRA showed the same thing on the BF16 model (perplexity 10.19 → 9.20 with KL 0.037 from the original). Perplexity rewards matching *the text*. KL rewards matching *the model*. Only the second one means "the quantized model still behaves like the model you chose".
2. **Distillation does what it's asked: −16% KL** (0.116 → 0.098), with perplexity back at BF16's level (10.13 vs 10.19). That's as much as lesson 20's best recipe (mixed FP8, −17%), at the same 6.4 GB and the same speed: it's all-NVFP4, no FP8 layers. The two should stack (Go deeper).
3. **The merged-BF16 rows separate the two effects.** Each trained model is measured twice: unquantized (what the training did to the weights) and quantized (training + rounding).
   - QAT: the training alone moved the model 0.203 away from the original, more than quantization ever did. Most of its final 0.243 comes from the training, not from NVFP4.
   - Distillation: the update alone is only 0.025 from the original, as expected: it's a *correction for rounding*, so applied without the rounding it slightly overshoots. Quantized, the rounding and the correction largely cancel, and the result (0.098) is closer to BF16 than plain rounding (0.116).
4. **Tasks don't move outside the noise.** Every NVFP4 row is within about a point of the baseline on GSM8K and MMLU, and all paired intervals overlap. The KL gain is real (130k positions measure it precisely); it's just too small to flip enough multiple-choice answers for 1,140 questions to see it. The merged-BF16 rows score +1.0 to +1.1 on MMLU, also inside their intervals: likely noise, not a gain.
5. **Fake quantization predicted the real checkpoint well.** Distillation's training-time KL (0.095, fake W4A4 on lesson 20's tokens) and the real checkpoint's (0.098, harness tokens) agree, although the export uses calibrated static activation scales and training used dynamic ones. For QAT, 0.265 vs 0.243.
6. **Limits:** one seed, 200 steps, 0.8 M tokens, rank 16. Longer distillation was still improving at step 200 (0.101 → 0.095 over the last 100 steps), so −16% is likely not the ceiling. The step time was ~13 s against my estimate of 10-12 s, and memory 38 GB against an estimated 35 GB.

## Go deeper

- **Full QAT** (train all weights, not LoRA) recovers more but needs optimizer states for 8 B parameters (lesson 29's memory maths: ~16 bytes per parameter = 128 GB, too much for one Spark without 8-bit Adam or two Sparks, lesson 37).
- **NVIDIA's path:** ModelOpt's `mtq.quantize(...)` inserts the same kind of fake quantizers into a model, and its QAT examples then train it with a normal trainer (optionally distilling from the original) and export.
- **Teacher top-k:** storing the teacher's top-100 logprobs instead of re-running it (like lesson 19 does) makes distillation cheaper when you train for many epochs.
- **Combine:** distill *on top of* lesson 20's mixed FP8/NVFP4 recipe; the methods target different things and should stack.
