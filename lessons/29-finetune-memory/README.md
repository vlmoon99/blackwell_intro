# 29 · Memory in practice: full fine-tune vs LoRA vs QLoRA on 128 GB

**Goal:** know before you start whether a fine-tune fits. Write down where every byte goes (weights, gradients, optimizer states, activations, logits), predict the peak for each method, then measure it on Qwen3-0.6B, 1.7B and 8B. The prediction is the skill; the measurement keeps it honest.

```bash
bash lessons/29-finetune-memory/run.sh --smoke    # Qwen3-0.6B, 3 steps per config, ~3 min
bash lessons/29-finetune-memory/run.sh            # 3 models x 4 methods x checkpointing on/off, ~25 min
```

Everything runs in the `bi-ft` image ([Dockerfile](Dockerfile)): the GB10 vLLM image plus `peft` and `bitsandbytes`, with the image's PyTorch kept. Each configuration runs in its own process ([memory.py](memory.py)), so each peak is clean. The batch is 4 sequences of 1,024 tokens, LoRA rank 16 on all 7 linears of every layer.

## 1. Where the bytes go

For `N` parameters (→ 06.09 for AdamW):

| Method | Weights | Gradients | Optimizer (AdamW m, v) | Bytes per parameter |
|---|---|---|---|---|
| Full, mixed precision (the textbook setup) | FP32 master 4 + BF16 copy 2 | 4 | 8 | **~16-18** |
| Full, pure BF16 (what we measure) | 2 | 2 | 4 (BF16 states) | **8** |
| Full, BF16 + 8-bit AdamW (bitsandbytes) | 2 | 2 | 2 | **6** |
| LoRA rank r (base frozen, BF16) | 2 | ≈ 0 | ≈ 0 | **≈ 2** |
| QLoRA (base frozen in NF4) | 0.5 + scales ≈ 0.56 | ≈ 0 | ≈ 0 | **≈ 0.6** |

The LoRA adapter is small: per linear `r × (in + out)` parameters. For Qwen3-8B at r = 16 on all 7 linears that's 43.6 M (0.5% of 8.2 B), and with FP32 weights, gradients and AdamW states it costs 0.7 GB.

**On top of that, per training step:**
- **Activations** saved for the backward pass: about `34 × d` bytes per token per layer in BF16 without checkpointing (Korthikanti et al., 2022, with fused attention), and `2 × d` with **gradient checkpointing** (only each layer's input is kept; the rest is recomputed in the backward pass, ~30% more compute).
- **Logits and loss**: `tokens × vocab` elements. Qwen3's vocabulary is 151,936, so one batch of 4 × 1,024 tokens has 622 M logits. Measured on GB10, the Hugging Face loss path holds **14 bytes per logit** at its peak (BF16 logits + an FP32 copy + log-softmax + gradients): **8.7 GB**, whatever the model size.

## 2. Measured

![memory](results/memory.png)

Full table with the per-phase peaks: [memory.md](results/memory.md). Batch 4 × 1,024 tokens, GB10, one idle GPU.

| Model | Method | Checkpointing | Predicted | Measured | Peak in | Tokens/s |
|---|---|---|---|---|---|---|
| 0.6B | full | on / off | 13.7 / 17.5 | 11.3 / 19.3 | backward | 3,711 / 4,434 |
| 0.6B | LoRA | on / off | 10.3 / 14.1 | 9.1 / 17.1 | backward | 3,099 / 4,107 |
| 0.6B | QLoRA | on / off | 9.7 / 13.4 | 9.3 / 18.7 | backward | 2,194 / 3,021 |
| 1.7B | full | on / off | 23.0 / 30.5 | 18.4 / 30.8 | backward | 2,087 / 2,462 |
| 1.7B | full, 8-bit Adam | on / off | 19.5 / 27.0 | 15.0 / 27.4 | backward | 2,303 / 2,763 |
| 1.7B | LoRA | on / off | 12.9 / 20.4 | 11.6 / 24.4 | backward | 1,814 / 2,461 |
| 1.7B | QLoRA | on / off | 10.9 / 18.4 | 11.3 / 27.4 | backward | 1,318 / 1,849 |
| **8B** | **full** | on / off | 75.5 / 94.8 | **81.9** / skipped (> 90 GB) | **optimizer** | 628 / - |
| 8B | full, 8-bit Adam | on / off | 59.1 / 78.4 | 49.5 / 72.4 | backward | 740 / 888 |
| 8B | LoRA | on / off | 27.0 / 46.3 | 25.7 / 57.2 | backward | 650 / 867 |
| 8B | QLoRA | on / off | 17.0 / 36.3 | 20.6 / 60.6 | backward | 490 / 676 |

### What you're seeing

1. **With checkpointing on, the formula lands within ~20%** for every model and method. Weights, gradients and optimizer states are exact arithmetic; the error is all in activations and temporaries.
2. **Without checkpointing it under-predicts, up to 2×.** Taking (off − on) as the saved activations gives **40-82 bytes × d per token per layer**, not the 34 assumed (0.6B: 70, 1.7B: 55, 8B: 40 for full fine-tuning). The 34·d rule was derived for GPT-style layers. Qwen3 also keeps the per-head q/k norms and the RoPE'd copies, and Qwen3-0.6B's attention is twice as wide as its hidden size (16 heads × 128 = 2,048 vs d = 1,024). Those are likely why the small models sit furthest above the rule.
3. **QLoRA without checkpointing is the worst miss** (1.7B: 27.4 vs 18.4 GB; 8B: 60.6 vs 36.3). Measured, it keeps ~70-80 bytes × d per token per layer, more than LoRA on the same model. The likely cause is that each 4-bit linear dequantizes its weight to BF16 for the matmul and saves extra tensors for the backward pass. QLoRA saves *weight* memory, but its activations cost more, so it only pays off with checkpointing on.
4. **The 8B full fine-tune peaks in the optimizer step: 81.9 GB, 6.5 GB above the prediction.** The forward peaks at 56.7, the backward at 65.7, and `AdamW.step()` adds ~16 GB on top of weights, gradients and states. That's about one more copy of the 16.4 GB of BF16 parameters, likely the temporaries of PyTorch's multi-tensor (`foreach`) AdamW. `foreach=False` or the fused AdamW would trade that memory for some speed. 8-bit AdamW doesn't show it (peak in backward, 49.5 GB) and is *faster* (740 vs 628 tok/s).
5. **Full fine-tuning of an 8B model fits on one Spark**: 82 GB in pure BF16 with checkpointing, 50 GB with 8-bit AdamW. On a 24 GB or 80 GB GPU neither fits without offloading or sharding.
6. **LoRA is not faster than full fine-tuning at 8B** (650 vs 628 tok/s with checkpointing), even though it skips the weight gradients, about 1/3 of the backward FLOPs. In return it uses 3.2× less memory. Counting FLOPs per token as 6N for LoRA and 8N for full fine-tuning (both with recompute), that's ~32 and ~41 TFLOPS achieved: a third to a half of the 87-98 TFLOPS BF16 matmul peak measured in lesson 02. Likely the extra small LoRA matmuls (7 per layer, FP32 adapters under autocast) and the cast overheads eat the FLOPs it saves; on a bigger batch the saving should show.
7. **Checkpointing costs 15-30% speed** (8B LoRA 650 vs 867 tok/s) for a 2.2× memory saving: on this machine memory is the scarcer resource, so leave it on.
8. **QLoRA is 25% slower than LoRA** (8B: 490 vs 650 tok/s): every forward and backward dequantizes NF4 to BF16. It earns its place only when the BF16 base doesn't fit: 32B+ on a Spark (section 3).

Three findings from building this lesson:
- **For a small model, the vocabulary is the biggest thing in memory.** 0.6 B parameters cost 1.2 GB as BF16 weights, but one batch of logits costs 8.7 GB, so LoRA and QLoRA barely help at 0.6B (9.1 and 9.3 GB vs 11.3 for full fine-tuning). Fixes that target this: fewer tokens per micro-batch, or a fused/chunked cross-entropy that never materializes the FP32 logits (Liger kernels, `torch.compile`).
- **Gradient checkpointing silently did nothing at first.** `from_pretrained` returns the model in **eval mode**, and Hugging Face only checkpoints in train mode. The first version of `memory.py` forgot `model.train()` and measured the same 19.3 GB with checkpointing on and off; with `model.train()` it drops to 11.3 GB. Always measure that a memory trick actually works.
- **NF4 is as accurate as NVFP4 per weight.** bitsandbytes' NF4 (16 levels placed at Gaussian quantiles, one FP32 scale per 64 weights) has 9.2% relative error on Gaussian data, NVFP4 9.5% (lesson 15). But NF4 has no tensor-core path: every forward dequantizes to BF16 first, which is point 8's slowdown.

## 3. What fits on 128 GB

Weights + gradients + optimizer only (add ~5-15 GB for activations and logits at a modest batch with checkpointing, and for full fine-tuning ~1 more copy of the parameters for the optimizer step, point 4). Keep ~25 GB for the OS and other programs, so ~100 GB is the working budget. The 8B row is confirmed by the measurements above:

| Model | Full, mixed (16 B/p) | Full, BF16 (8 B/p) | Full, 8-bit Adam (6 B/p) | LoRA (≈2 B/p) | QLoRA (≈0.6 B/p) |
|---|---|---|---|---|---|
| 8B | 131 GB ✗ | 66 GB ✓ | 49 GB ✓ | 16 GB ✓ | 5 GB ✓ |
| 14B | 224 GB ✗ | 112 GB ✗ | 84 GB ✓ | 28 GB ✓ | 8 GB ✓ |
| 32B | 512 GB ✗ | 256 GB ✗ | 192 GB ✗ | 64 GB ✓ | 19 GB ✓ |
| 70B | 1,120 GB ✗ | 560 GB ✗ | 420 GB ✗ | 140 GB ✗ | 42 GB ✓ |

**Why unified memory changes the usual story.** On a PC GPU (24-80 GB VRAM) the classic tricks are *offloading*: park optimizer states or frozen weights in CPU RAM and stream them over PCIe. On GB10 the CPU and GPU share the same 128 GB (lesson 01), so offloading doesn't free anything; it only moves bytes between two names for the same memory. The levers that do work here are the ones that shrink bytes: BF16 or 8-bit optimizer states, LoRA, 4-bit bases, checkpointing, and smaller logits. The flip side: 128 GB at ~260 GB/s is a lot of *capacity* and little *bandwidth*, so the Spark can fine-tune a model that would need several datacenter GPUs to hold, just slowly.

## Go deeper

- **Pure BF16 training** (BF16 weights and states, no FP32 master) is cheap, but small updates can vanish when added to large BF16 weights (lesson 04: BF16 has 8 bits of mantissa). Stochastic rounding or Kahan summation fixes it; lesson 31 looks at low-precision training properly.
- **Paged / fused optimizers:** bitsandbytes' `PagedAdamW` uses unified memory on discrete GPUs; on a Spark it's all one pool anyway.
- **Chunked loss:** compute the cross-entropy in slices of the sequence, so only one slice of FP32 logits exists at a time. For Qwen3-0.6B it would cut the 8.7 GB to well under 1 GB.
