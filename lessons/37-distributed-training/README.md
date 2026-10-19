# 37 · Distributed training and fine-tuning: DDP and FSDP on two Sparks

**Goal:** train on both Sparks at once and measure what the link costs. First lesson 28's tiny GPT with the two standard data-parallel schemes, **DDP** and **FSDP**, then lesson 30's LoRA fine-tune of Qwen3-8B. Every run keeps the same batch per GPU (weak scaling), so perfect scaling is exactly 2× one Spark's tokens/s.

```bash
bash lessons/37-distributed-training/run.sh            # ~25 min, both GPUs idle
```

[run.sh](run.sh) starts `torchrun --nnodes 2` on both Sparks (one process each). The tiny GPT runs with the repo's own Python environment on the host, the LoRA run inside the `bi-ft` image from lesson 29; NCCL talks RDMA over both rails (lesson 35). [dist_gpt.py](dist_gpt.py) and [dist_lora.py](dist_lora.py) do the work.

## 1. What has to cross the link

| Scheme | Each GPU holds | Per step, over the link |
|---|---|---|
| **DDP** | the full model, gradients and optimizer | all-reduce of all gradients: for 2 GPUs each FP32 gradient byte crosses once each way |
| **FSDP** | half of the parameters, gradients and optimizer states | all-gather the parameters before each layer (forward and backward), reduce-scatter the gradients |
| **LoRA + DDP** | the full frozen 8 B model + the adapter | all-reduce of the **adapter's** gradients only: 43.6 M parameters, 175 MB in FP32 |

Napkin: gradient bytes ÷ 24.2 GB/s (both rails, lesson 35). For the 57 M-parameter tiny GPT that's 228 MB ≈ 9.4 ms per step, against a ~94 ms step on one Spark: at most 10% extra if nothing overlapped. For FSDP, each GPU moves about the same (half the parameters gathered twice in BF16 plus half the gradients in FP32). DDP and FSDP also overlap most of it with the backward pass.

## 2. Measured

Full table: [scaling.md](results/scaling.md), raw: `results/raw/`.

| Model | Setup | tokens/s | Step | vs 1 Spark | Efficiency | Gradient sync adds | Napkin: bytes ÷ link |
|---|---|---|---|---|---|---|---|
| tiny GPT base (57 M) | 1 Spark | 87,534 | 93.6 ms | 1.00× | | | |
| | 2 Sparks, DDP | 153,148 | 107.0 ms | **1.75×** | 87% | **13.9 ms** | 9.4 ms |
| | 2 Sparks, FSDP | 151,400 | 108.2 ms | **1.73×** | 86% | | 9.4 ms |
| tiny GPT large (152 M) | 1 Spark | 37,973 | 215.7 ms | 1.00× | | | |
| | 2 Sparks, DDP | 64,403 | 254.4 ms | **1.70×** | 85% | **38.9 ms** | 25.2 ms |
| | 2 Sparks, FSDP | 63,933 | 256.3 ms | **1.68×** | 84% | | 25.2 ms |
| Qwen3-8B LoRA r16 | 1 Spark | 535 | 6.49 s | 1.00× | | | |
| | 2 Sparks, DDP | 1,050 | 6.60 s | **1.96×** | **98%** | | 7.2 ms |

### What you're seeing

1. **The LoRA fine-tune scales almost perfectly** (1.96×). Each step computes for 6.5 s and then all-reduces only the adapter's 175 MB of gradients (~7 ms on the link). Communication is 0.1% of the step. Fine-tuning a big model with a small adapter is the ideal job for two Sparks: lesson 30's 46-minute run would take ~24.
2. **The tiny GPT pays 13-16% for the second Spark** (1.68-1.75×). A step is short (94 ms) and the whole model's gradients have to cross: the measured sync cost (13.9 ms) is 1.5× the napkin's bytes ÷ 24.2 GB/s. The difference is likely NCCL not reaching full bandwidth at DDP's 25 MB bucket size (lesson 35: ~18 GB/s at 8-32 MiB, not 22.8) plus the part of the all-reduce that can't overlap with the backward pass (the last buckets finish after it).
3. **FSDP costs about the same as DDP here** (1.73× vs 1.75×) and saves memory (2.45 vs 3.42 GB peak for base). It moves the same bytes, just as all-gathers and reduce-scatters instead of one all-reduce. For a model this small the memory saving doesn't matter; for one that doesn't fit on one Spark it's the only option of the two.
4. **Bigger model, same efficiency.** Large has 2.7× the parameters (more bytes to sync) and 2.3× the compute per step, so the ratio barely moves (DDP 85% vs 87%, FSDP 84% vs 86%). The gradient sync grows with the bytes (13.9 → 38.9 ms, again ~1.5× the napkin), but most of it overlaps with the longer backward pass, so the step grows by only 39 ms on top of 216. Efficiency is set by compute per byte of gradient, which grows with tokens per step, not with model size.

### When NCCL can't register memory

Host-side DDP of the large model first failed to start in 3 of 4 attempts with `ibv_reg_mr_iova2 failed with error Cannot allocate memory` on Spark-1 (never on Spark-2). Our workarounds (`NCCL_DMABUF_ENABLE=0`, pauses between jobs, retries) made it rarer but didn't remove it, and the RDMA device showed no leaked registrations (`rdma resource show`: 0 memory regions between runs). The cause was a boot setting: Spark-1 lacked `kho=off` (lesson 35). With it installed, the run above started on the first try. The practical rules: **when one of two identical machines fails, diff their boot settings and packages first**, retry a failed multi-node start before deep debugging, and check the first log lines for `NET/IB` (lesson 35).

## Go deeper

- **Why not tensor parallel for training?** It all-reduces activations twice per layer, forward *and* backward, for every micro-batch: lesson 36's latency problem times three. Across a 25 GB/s link, data parallelism (whose traffic is one big, overlappable transfer per step) is the right first choice.
- **Bigger models:** FSDP's real job is memory: it splits parameters, gradients and optimizer states, so two Sparks can full-fine-tune a model that needs more than 128 GB (lesson 29: Qwen3-8B full fine-tuning peaks at 82 GB on one). The communication cost grows with the parameter count, while compute grows with parameters × tokens, so bigger batches keep the efficiency up.
- **Gradient accumulation:** do k micro-batches per optimizer step and the gradient sync happens once per k. That's the simplest way to hide a slow link.
