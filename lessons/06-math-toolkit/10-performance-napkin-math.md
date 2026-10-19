# 06.10 · Performance napkin maths

**Why on the Spark:** before downloading a 40 GB checkpoint or starting a 20-hour fine-tune, five lines of arithmetic tell you whether it fits, how many tokens/s it can reach, and whether a second Spark would help. Every later Part checks its measurements against these formulas.

```bash
uv run -q lessons/06-math-toolkit/10_performance_napkin_math.py
```

## Counting parameters from a config

A decoder-only transformer with L layers, hidden size d, `h_q` query heads, `h_kv` key/value heads (GQA), head dim `d_h`, MLP width `f` and vocab V:

```
attention / layer  = d·(h_q·d_h)  [Q]  + 2·d·(h_kv·d_h)  [K,V]  + (h_q·d_h)·d  [O]
MLP / layer        = 3·d·f                     (SwiGLU: gate, up, down)
MoE MLP / layer    = E · 3·d·f_e  + d·E          (E experts + router; only k experts run per token)
norms              = 2·d per layer               (negligible)
embeddings         = V·d   (+ V·d again for an untied LM head)
N = L·(attention + MLP) + embeddings
```

GQA makes K and V small: Qwen3-8B has 8 KV heads for 32 Q heads, so K and V are 4× smaller than Q. The MLP is usually **~2/3 of the parameters**.

→ used in lessons 16, 23 and 29

## FLOPs per token

```
forward FLOPs/token ≈ 2·N_active  +  4·L·(h_q·d_h)·ctx     (weights term + attention scores and values)
training            ≈ 3 × forward  →  6·N per token
```

The attention term only matters once ctx is a sizeable fraction of `N/(2·L·d)`: tens of thousands of tokens for an 8B model.

→ used in lessons 23 and 28

## Prefill vs decode (the roofline, lesson 02)

| Phase | Tokens per weight read | Intensity | Bound by |
|---|---|---|---|
| Prefill (your prompt) | thousands | ~2·tokens/bytes_per_param FLOP/B | **compute** → TFLOPS |
| Decode, 1 user | 1 | ~2/bytes_per_param FLOP/B (≈1 for BF16) | **memory** → GB/s |
| Decode, batch B | B | ~2·B/bytes_per_param | memory until B ≈ B*, then compute |

```
decode   tokens/s ≤ BW / (bytes of weights read per token + KV bytes read per token)
prefill  time-to-first-token ≈ 2·N_active·prompt_len / (MFU · peak)
batch crossover  B* ≈ peak_FLOPS / (2 · BW / bytes_per_param)   = 84e12/(2·217e9/2) ≈ 390 for BF16
```

B* is about the same for every format. FP8 halves the bytes and doubles the peak, so it cancels out. **One-user decode leaves >99% of the tensor cores idle.** Batching serves more users for almost nothing until B*.

→ used in lessons 16, 25 and 26

## KV cache

```
KV bytes = 2 (K and V) · L · h_kv · d_h · bytes_per_value · ctx · batch
```

Every decode step re-reads the whole KV cache of its sequence. At long context, the KV cache can cost more bandwidth than the weights (see Qwen3-30B-A3B @ 32k below). FP8 KV halves it, and paged attention (lesson 24) stops fragmentation from wasting it.

→ used in lessons 23, 24 and 26

## MoE: total vs active

All experts must be **stored** (memory follows `N_total`), but each token only **reads** the router's top-k experts (speed follows `N_active`). Qwen3-30B-A3B stores 30.5 B parameters and reads ~3.3 B per token. On a bandwidth-starved, memory-rich box like the Spark, that's the best trade there is.

→ used in lessons 16 and 21

## Training time and Amdahl

```
training time = 6·N·D / (MFU · peak)          (LoRA ≈ 4·N·D: no weight gradients)
Amdahl: speedup = 1 / ((1 − p) + p/s)          (p = fraction that gets faster by s)
```

Amdahl applies everywhere: if attention is 30% of a step and you make the matmuls 2× faster, the step only gets 1/(0.3 + 0.7/2) = 1.54× faster.

→ used in lessons 13, 28 and 31

## Two Sparks

Three ways to split work over the CX7 link (200 Gb/s ≈ **25 GB/s per port, spec**):

| Scheme | What is split | Communication | Good for |
|---|---|---|---|
| **Tensor parallel (TP)** | every weight matrix, across nodes | 2 all-reduces of a hidden vector **per layer per token** | decode speed: each node reads only half the weights, so **bandwidth adds up** |
| **Pipeline parallel (PP)** | layers 1..L/2 on node A, the rest on B | one activation hand-off per token | **capacity** (models that don't fit on one node). One user gets no speedup, because the nodes take turns |
| **Data parallel (DP)** | the batch, with a full model copy each | gradient all-reduce of ~2·N bytes per step (BF16) | training throughput, when the model fits on one node |

```
ring all-reduce time ≈ 2·(n−1)/n · bytes / link_BW  +  2·(n−1) · latency
TP decode per token  ≈ (bytes_read / n) / BW   +   2·L · t_allreduce
```

For decode, the message is tiny: `d · 2` bytes = 8 KB for d = 4096, which is ~0.3 µs of bandwidth. **Latency dominates**: 2·L all-reduces × ~10-30 µs each is 1.5-3 ms per token, whatever the model size. So TP helps when the per-token weight read is large (big dense models), and helps little for small or MoE models, which are already fast. For DP training, the gradient all-reduce of an 8B model is 16 GB per step, about **0.65 s at 25 GB/s**. Large batches or LoRA (tiny gradients) are what make DP training work across the link.

→ used in lessons 35-38

## Run it

The GEMV measurement (d) is a real GPU timing. Everything else is **computed** from public configs plus the bandwidth (217 GB/s) and peaks (84 / 167 / 296 TFLOPS) from the first runs of lessons 02 and 04. Their re-runs measured 265 GB/s and 90 / 182 / 324 TFLOPS, which would raise every decode bound below by ~22%. Assumptions: ~115 GB usable memory, BF16 KV cache, NVFP4 = 4.5 bits/param, and an all-reduce latency of **20 µs (assumed, not measured yet)**.

**(a) Parameter counts** ([10_param_counts.md](results/10_param_counts.md)): the formulas reproduce the published totals.

| model | attention | MLP / experts | embed + head | total (computed) | active/token | published |
|---|---|---|---|---|---|---|
| Qwen3-8B | 1.51 B | 5.44 B | 1.24 B | 8.19 B | 8.19 B | 8.2 B |
| Qwen3-30B-A3B | 0.91 B | 29.00 B | 0.62 B | 30.53 B | 3.35 B | 30.5 B / 3.3 B |
| Llama-3-70B | 12.08 B | 56.37 B | 2.10 B | 70.55 B | 70.55 B | 70.6 B |

**(b) Upper bound on decode tokens/s for one user** (computed, [10_decode_bound.md](results/10_decode_bound.md)):

| model | format | weights | 1 Spark @4k | 2 Sparks TP @4k | 1 Spark @32k | 2 Sparks TP @32k |
|---|---|---|---|---|---|---|
| Qwen3-8B | BF16 | 16 GB | 14 | 27 | 11 | 21 |
| Qwen3-8B | NVFP4 | 5 GB | 45 | 79 | 24 | 45 |
| Qwen3-30B-A3B | FP8 | 31 GB | 63 | 101 | 35 | 61 |
| Qwen3-30B-A3B | NVFP4 | 17 GB | **103** | 147 | 44 | 75 |
| Llama-3-70B | BF16 | 141 GB | doesn't fit | 3 | doesn't fit | 3 |
| Llama-3-70B | NVFP4 | 40 GB | 5 | 10 | 4 | 8 |

- **TP=2 is nearly 2× for big dense models** (70B: 5 → 10). For the fast MoE it's only 1.4× (103 → 147), because the assumed 1.9 ms of all-reduce latency per token is a big slice of a 10 ms token.
- **Context length eats bandwidth.** Qwen3-30B-A3B in NVFP4 drops from 103 to 44 tok/s at 32k context, because re-reading 3.2 GB of KV per token costs more than its ~1.7 GB of active weights.
- These are ceilings. Real engines land at roughly 60-85% of them, and lesson 25 measures how close they get.

**(c) KV cache** (computed, [10_kv_cache.md](results/10_kv_cache.md)):

| model | KV per token | per 1k tokens | per 32k sequence | free after NVFP4 weights | 32k sequences (BF16 / FP8 KV) |
|---|---|---|---|---|---|
| Qwen3-8B | 144 KiB | 0.147 GB | 4.83 GB | 110 GB | 22 / 45 |
| Qwen3-30B-A3B | 96 KiB | 0.098 GB | 3.22 GB | 98 GB | 30 / 60 |
| Llama-3-70B | 320 KiB | 0.328 GB | 10.74 GB | 75 GB | 7 / 14 |

**(d) Measured: does decode really follow BW / bytes?** `y = x @ Wᵀ` with a 2.95 GB BF16 weight, for M tokens at once ([10_gemv_batch_sweep.md](results/10_gemv_batch_sweep.md)). These numbers are from a run with the GPU otherwise idle. When another program was using the GPU, the times got 2-3× worse, so close other GPU users before you run it.

| batch M | time (measured) | GB/s (measured) | TFLOPS (measured) | roofline prediction |
|---|---|---|---|---|
| 1 | 15.98 ms | 185 | 0.2 | 13.61 ms |
| 8 | 11.90 ms | 249 | 2.0 | 13.63 ms |
| 32 | 14.09 ms | 211 | 6.7 | 13.71 ms |
| 128 | 15.92 ms | 191 | 23.7 | 14.04 ms |
| 256 | 23.44 ms | 134 | 32.3 | 14.47 ms |
| 512 | 20.47 ms | 162 | 73.8 | 18.00 ms |
| 1024 | 33.72 ms | 110 | 89.7 | 36.00 ms |
| 2048 | 70.74 ms | 63 | 85.5 | 71.99 ms |

- **The time is flat from 1 to 128 tokens**, just as the roofline predicts: 128 users cost the same as 1. The bandwidth model is right to within ~15%.
- M = 8 reaches 249 GB/s, above the 217 GB/s the predictions use. Lesson 02's re-run measured 265 GB/s for a pure read stream, so 249 is normal for a read-only kernel.
- **M = 1 is slower than M = 8.** cuBLAS uses a different GEMV kernel for a single row, and it doesn't saturate memory. That's exactly the kind of gap a hand-written decode kernel closes (Part 4).
- The crossover is between 512 and 1024 (predicted B* ≈ 390). M = 256 is a slow kernel choice, not physics. Past B*, it's flat at ~86-90 TFLOPS: compute-bound.

**(e) Compute-bound jobs**, computed at an assumed 50% MFU ([10_compute_bound.md](results/10_compute_bound.md)):

| job | format | FLOPs | time |
|---|---|---|---|
| Time to first token, Qwen3-8B, 4k prompt | BF16 | 6.7×10¹³ | 1.6 s |
| Time to first token, Qwen3-8B, 4k prompt | NVFP4 | 6.7×10¹³ | 0.45 s |
| Time to first token, Qwen3-30B-A3B, 4k prompt | NVFP4 | 2.8×10¹³ | 0.19 s |
| Pre-train 0.6B from scratch, 12B tokens (Chinchilla) | BF16 | 4.3×10¹⁹ | 11.9 days |
| Full fine-tune 0.6B on 100M tokens | BF16 | 3.6×10¹⁷ | 2.4 h |
| LoRA fine-tune Qwen3-8B on 100M tokens | BF16 | 3.3×10¹⁸ | 21.7 h |

## Cheat sheet

| What | Formula |
|---|---|
| Attention params / layer | `d·h_q·d_h + 2·d·h_kv·d_h + h_q·d_h·d` |
| MLP params / layer | `3·d·f` (SwiGLU) |
| Forward FLOPs / token | `2·N_active` (+ `4·L·h_q·d_h·ctx`) |
| Training FLOPs | `6·N·D` |
| Decode bound | `tok/s ≤ BW / (weight bytes read + KV bytes)` |
| KV cache | `2·L·h_kv·d_h·bytes·ctx·batch` |
| Batch crossover | `B* ≈ peak / (2·BW/bytes_per_param)` ≈ 390 on GB10 |
| Time to first token | `2·N_active·prompt / (MFU·peak)` |
| Amdahl | `1 / ((1−p) + p/s)` |
| Ring all-reduce | `2(n−1)/n · bytes/BW + 2(n−1)·latency` |
| TP decode | `bytes/(n·BW) + 2·L·t_allreduce` |
| DP gradient sync | `2·N` bytes per step (BF16) |

## Go deeper

- Kipply, *Transformer Inference Arithmetic* (kipp.ly/transformer-inference-arithmetic/): the classic napkin-maths post.
- Google DeepMind / JAX team, *How to Scale Your Model* (jax-ml.github.io/scaling-book/): rooflines, TP/PP/DP and communication costs.
- Pope et al., *Efficiently Scaling Transformer Inference* (2022): the formal version of prefill vs decode and partitioning.
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* (2021): tensor + pipeline + data parallel.
- NVIDIA `nccl-tests` (github.com/NVIDIA/nccl-tests): what lesson 35 uses to replace the assumed 20 µs with a measured number.
