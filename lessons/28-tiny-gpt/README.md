# 28 · Train a tiny GPT from scratch, and measure MFU

**Goal:** train a language model end to end on one GB10: a 57 M-parameter GPT built like Qwen3 in miniature, on 300 MB of children's stories, in about 15 minutes. Along the way, measure the number that tells you how well training uses the hardware, **MFU** (model FLOPs utilization), and account for every byte of training memory. Part 9 builds on this: lesson 29 does the same memory sums for an 8 B model.

```bash
uv run -q lessons/28-tiny-gpt/data.py      # once: TinyStories, 300 MB train slice + 22 MB validation (models/, gitignored)
uv run -q lessons/28-tiny-gpt/check.py     # correctness checks, ~1 min
uv run -q lessons/28-tiny-gpt/run.py       # all experiments, ~30 min on an idle GPU
```

Single runs: `uv run -q lessons/28-tiny-gpt/train.py --size base --steps 4000` (add `--fp32`, `--no-compile`, `--batch 64`).

## 1. The model: Qwen3 in miniature

[model.py](model.py) is the same architecture as the Qwen3-8B we quantized in Part 7 and ran by hand in lesson 23, minus the size:

| | Qwen3-8B | our `base` |
|---|---|---|
| layers × hidden | 36 × 4096 | 8 × 768 |
| attention | 32 query heads, 8 KV heads (GQA), q/k norm | 12 heads (plain multi-head) |
| MLP | SwiGLU, 12,288 inner | SwiGLU, 2,048 inner |
| norm, positions | pre-norm RMSNorm, RoPE | same |
| vocabulary | 151,936 BPE tokens | **256 bytes** |
| parameters | 8.2 B | 56.8 M (non-embedding) |

**Byte-level tokens** keep it self-contained: no tokenizer to train or download, and the data file *is* the token ids. The price is about 4× more tokens per word than BPE, so the model needs more steps to "see" the same text, and the loss is per byte rather than per word.

The data is [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan & Li, 2023): short stories in simple English, written by GPT-4 so that small models can learn grammatical, coherent text. [data.py](data.py) fetches the first 300 MB of the training file with one HTTP range request.

**Checks before training** ([check.py](check.py), [results/check.md](results/check.md)):

| Check | Result |
|---|---|
| loss at init ≈ ln 256 = 5.545 (every byte equally likely, → 06.06) | 5.638 |
| causal: editing token 300 changes nothing before it | max change 0.0 (after it: 1.07) |
| RoPE: q·k depends only on the distance (10→3 vs 50→43) | difference 2.9e-6 |
| can it learn? overfit one batch of random bytes in 150 steps | loss 0.001 |
| `torch.compile` vs eager on sm_121 | max logit difference 7.8e-3 (BF16 rounding) |

## 2. The training loop

[train.py](train.py), in the order it happens each step:
1. **Batch:** 32 random windows of 513 bytes; input = the first 512, target = the same shifted by one (next-byte prediction).
2. **Forward under BF16 autocast:** matmuls run on BF16 tensor cores, the loss is computed in FP32. Weights stay FP32 ("mixed precision").
3. **Cross-entropy** = −log p(correct next byte), averaged (→ 06.06). Divide by ln 2 for **bits per byte**.
4. **Backward:** autograd applies the chain rule layer by layer (→ 06.02), and gives one gradient per weight.
5. **Clip** the gradient norm to 1.0, so one bad batch can't blow up the weights.
6. **AdamW** (→ 06.09): per-weight step sizes from running averages of the gradient and its square, β = (0.9, 0.95), weight decay 0.1.
7. **Learning rate:** linear warm-up for 200 steps (Adam's averages start empty and noisy), then cosine decay to 10% of the peak 1e-3.

Every 100 steps: validation loss on held-out stories; every 1,000 steps: a sample.

## 3. MFU: how much of the GPU does training use?

```
FLOPs per token ≈ 6·N + 12·L·d·T
```

`6·N`: every weight does one multiply-add (2 FLOPs) in the forward pass and two in the backward (gradient for the input, gradient for the weight) (→ 06.09). `12·L·d·T` adds the attention scores and weighted sums, which have no weights. For `base`: 6 × 56.8 M + 12 × 8 × 768 × 512 = **0.379 GFLOP per token**.

**MFU = tokens/s × FLOPs per token ÷ peak.** The peak is the best BF16 matmul throughput lesson 02 measured on this GPU. MFU is honest because it counts only the FLOPs the model *needs*: recomputation, padding and overheads don't count as useful work.

Measured on an idle GPU ([results/mfu.md](results/mfu.md)); MFU is against **97.5 TFLOPS**, the peak from the latest lesson 02 run:

| Setup | Model | Tokens/s | TFLOPS | MFU | Peak memory |
|---|---|---|---|---|---|
| FP32, eager | base (57 M) | 21,900 | 8.3 | 8.5% | 5.5 GB |
| BF16 autocast, eager | base | 45,600 | 17.3 | 17.7% | 3.8 GB |
| BF16, `torch.compile` | base | 87,400 | 33.1 | 34.0% | 3.1 GB |
| BF16, compile, batch 64 | base | 93,600 | 35.4 | 36.4% | 9.7 GB |
| BF16, compile, batch 32 | large (152 M) | 40,100 | 39.7 | **40.7%** | 10.9 GB |

Against the 87.1 TFLOPS of the committed lesson 02 run, the same numbers are higher: compiled base 38%, `large` 46%. The peak you divide by matters as much as the run, so always say which one you used.

### What you're seeing

1. **BF16 doubles the speed, and also cuts memory.** FP32 → BF16 autocast: 8.3 → 17.3 TFLOPS. PyTorch keeps FP32 matmuls in full FP32 by default (TF32 is off unless you enable it), so they run far below the BF16 tensor-core rate (lesson 04's precision ladder), and every activation is twice the bytes.
2. **`torch.compile` doubles it again** (17.3 → 33.1 TFLOPS) without touching the maths. In eager mode every RMSNorm, RoPE, SiLU·mul and residual add is its own kernel that reads and writes the whole activation tensor. At d = 768 those memory-bound kernels take about as long as the matmuls. Inductor fuses them into a few Triton kernels (lesson 07's idea, done automatically). It also uses less memory (3.1 vs 3.8 GB), because fused kernels don't keep their intermediates for the backward pass.
3. **A 4× bigger batch buys only 7%** (33.1 → 35.4). The matmuls at batch 16 × 512 = 8,192 rows are already big enough; what's left isn't the matmuls.
4. **A bigger model helps more** (`large`, d = 1024: 40.7%). Lesson 02's sweep showed that a matmul needs to be large in *every* dimension to approach the peak. Our 768-wide layers are small for 48 SMs, so each kernel likely spends a larger share of its time starting, finishing and waiting on memory.
5. **What eats the other ~60%** (not profiled here, so these are the likely shares): the non-matmul kernels that compile can't remove (softmax inside attention, norms, the loss over 256 classes); attention at T = 512 is short and runs below peak; the AdamW step reads and writes 16 bytes per parameter every step, pure bandwidth; and kernel-launch gaps between ~hundreds of small kernels per step. Large clusters training big models report 35-55% MFU. A 57 M model on one GPU at 34-41% is in that range.

## 4. Where training memory goes

```
weights FP32        4 B / param
gradients FP32      4 B / param
AdamW m and v       8 B / param        → 16 bytes per parameter before a single activation
activations         ≈ 34 · s · b · d · L bytes   (BF16, no recomputation; SDPA never stores the T×T scores)
```

Measured ([results/memory.md](results/memory.md)):

| Setup | Weights + grads + Adam (16 B/param) | Activations (formula) | Formula total | Measured peak |
|---|---|---|---|---|
| FP32, eager · base | 0.91 GB | - | - | 5.50 GB |
| BF16 eager · base, batch 16 | 0.91 GB | 1.71 GB | 2.62 GB | 3.83 GB |
| BF16 compiled · base, batch 16 | 0.91 GB | 1.71 GB | 2.62 GB | 3.08 GB |
| BF16 compiled · base, batch 64 | 0.91 GB | 6.85 GB | 7.76 GB | 9.68 GB |
| BF16 compiled · large, batch 32 | 2.44 GB | 6.85 GB | 9.28 GB | 10.93 GB |

- **Activations, not weights, dominate** at this size: 0.9 GB of state against 2-10 GB of activations, which grow linearly with batch (batch 16 → 64: +6.6 GB measured, +5.1 GB by the formula).
- **The formula is a floor, not a forecast.** It was derived for a GPT with a 4·d MLP; ours is SwiGLU with three matrices and two 2,048-wide intermediates, and RoPE makes extra copies of q and k. Those likely explain most of the 0.5-1.9 GB gap. The PyTorch caching allocator adds some slack too. Compiled runs land closest, because fusion stores fewer intermediates.


The 16 bytes per parameter is the number to remember. Our 57 M model needs under 1 GB for it; **Qwen3-8B would need 131 GB**, more than the whole Spark, before any activation. That's why lesson 29 compares full fine-tuning with LoRA (train a few million new weights, freeze the rest) and QLoRA (also store the frozen weights in 4 bits).

## 5. Results

![training](results/training.png)

**Main run** ([results/train_main.json](results/train_main.json)): `base`, BF16 + compile, batch 32, 4,000 steps = 65.5 M bytes, **12.7 minutes**, 89,200 tokens/s (33.8 TFLOPS, 35% MFU of 97.5). Final validation loss **0.499 nats per byte = 0.72 bits per byte**.

Same 24.6 M tokens, three sizes ([results/scaling.md](results/scaling.md)):

| Model | Params (non-embedding) | Val loss | Bits per byte | Minutes |
|---|---|---|---|---|
| tiny | 3.2 M | 0.710 | 1.03 | 0.7 |
| small | 19.1 M | 0.604 | 0.87 | 4.2 |
| base | 56.8 M | 0.566 | 0.82 | 4.6 |
| base, main run (65.5 M tokens) | 56.8 M | **0.499** | **0.72** | 12.7 |

Samples ([results/samples.md](results/samples.md), prompt "Once upon a time", temperature 0.8):

```
step 1000 (val 0.66): ... there was a little girl named Lucy. She had a big icross that she loved to pour one.
                      She lived pouring things in a big tree with many tengues.
step 3999 (val 0.50): ... there was a little girl named Daisy. Daisy liked to play with her friends. One day,
                      she wanted to make a cake for herself. So, she went to the store and bought a new friend.
```

### What you're seeing

1. **Most of the learning happens in the first minute.** Validation loss drops from 5.05 to 1.36 in 100 steps (1.7 M bytes) and to 0.80 by step 500: first which bytes are letters and spaces, then words. Everything after that, 0.80 → 0.50 over 3,500 steps, is grammar, names and story logic.
2. **By step 1,000 it writes English; by the end it writes stories.** Step 1,000 still makes up words ("icross", "tengues"). The final model keeps a character, a goal and a sequence of events, with only a gentle logic slip ("bought a new friend").
3. **Train and validation stay together** (0.492 vs 0.499 at the end). 65 M bytes is a fifth of the 300 MB file, and the windows are drawn at random, so the model rarely sees the same text twice and has nothing to memorize.
4. **Bigger model, same data, lower loss**, with diminishing returns: 6× more parameters (tiny → small) buys 0.106 nats, the next 3× (small → base) only 0.038. And more data for the same model (base: 24.6 → 65.5 M tokens) buys 0.067, more than tripling the size did. By Chinchilla's rule of ~20 tokens per parameter, `base` wants ~1.1 B tokens; at 65 M it is far from done, so more steps would help more than a bigger model.
5. **0.72 bits per byte is low because TinyStories is easy:** a small vocabulary, simple sentences, very repetitive structure. On general web text the same model would score far worse; the dataset was designed so that small models can succeed.

## Go deeper

- **Loss in bits per byte** lets you compare with any byte-level model or compressor: gzip on English text is ~2.5-3 bits per byte; good LLMs are below 1.
- **Recomputation** (activation checkpointing): throw activations away in the forward pass and recompute them in the backward. ~30% more FLOPs, a fraction of the memory. It's what makes long sequences trainable.
- **Try:** `--size large --steps 4000` (~3× the time) and compare the samples; or set `seq` to 1024 in `model.py` and watch the attention term in FLOPs per token grow.
- **References:** Karpathy's nanoGPT (the same loop at GPT-2 scale), the PaLM paper's MFU definition (Chowdhery et al., 2022), Korthikanti et al. 2022 for the activation-memory formula.
