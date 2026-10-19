# 24 · Attention kernels: FlashAttention and a paged KV cache

**Goal:** write the two attention kernels every LLM engine has, in Triton, for Qwen3-8B's shapes (32 query heads, 8 KV heads, head dim 128): a **FlashAttention** prefill kernel that never writes the score matrix to memory, and a **decode** kernel that reads the KV cache through a **page table**, like vLLM's PagedAttention. Check both against PyTorch, time them, and simulate why paging matters.

```bash
uv run -q lessons/24-attention-kernels/check.py       # correctness, ~30 s
uv run -q lessons/24-attention-kernels/paged_sim.py   # memory allocator simulation, CPU, ~1 s
uv run -q lessons/24-attention-kernels/run.py         # timings, ~5 min, needs an idle GPU
```

The kernels are in [attention.py](attention.py), about 200 lines with comments.

## 1. Naive attention and its memory traffic

For one head: `S = Q Kᵀ / √d`, `P = softmax(S)` row by row, `O = P V`. Written as three PyTorch operations (`naive_attention`), `S` and `P` are real tensors in memory, `T × T` per head:

```
prompt of 4,096 tokens, 32 heads, FP32 scores:  32 × 4096² × 4 B = 2.1 GB   written, read, written, read again
the K and V it is computed from:                 2 × 8 × 4096 × 128 × 2 B = 17 MB
```

The scores are **125× bigger than the inputs**, and they're quadratic in length. The maths is ~2·T²·d per head, but the memory traffic is ~several·T² bytes, so the naive version spends its time moving `S` around, not multiplying (→ 06.10, the roofline of lesson 02). At 8k tokens it doesn't even fit comfortably (8.6 GB per copy), which is why run.py stops naive at 4k.

## 2. Online softmax: softmax in one pass

Softmax needs the row max (for stability) and the row sum before it can produce anything: normally two passes over the row (lesson 07). The trick that makes FlashAttention possible: **keep a running max `m` and a running sum `l`, and fix up the old sum when the max changes**:

```
for each new chunk c of the row:
    m_new = max(m, max(c))
    l     = l · exp(m − m_new) + Σ exp(c − m_new)      # old terms were relative to the old max: rescale them
    m     = m_new
softmax(x)_i = exp(x_i − m) / l
```

The same rescaling works for the output: keep `acc = Σ p_j · v_j` and multiply it by `exp(m − m_new)` whenever the max moves. At the end, `O = acc / l`. One pass, no `S` in memory. ([check.py](check.py), [online_softmax.md](results/online_softmax.md))

| Softmax of 100,000 values (scale 8) | Max error vs FP64 |
|---|---|
| textbook `exp(x) / Σ exp(x)`, FP32 | 4.1e-07 |
| two-pass (subtract max first), FP32 | 4.1e-07 |
| online, chunks of 1,000, FP32 | 6.2e-07 |
| online, chunks of 64, FP32 | 1.1e-06 |
| textbook on `[1000, 999, 0]` | `nan, nan, 0` (exp(1000) overflows) |
| online on `[1000, 999, 0]` | `0.7311, 0.2689, 0` (correct) |

The online version is as accurate as the two-pass one to within float rounding (each rescale adds a little), and like the two-pass one it never overflows.

## 3. FlashAttention prefill in Triton

`_flash_prefill_kernel`: one program per (64 query rows, head). It loads its `Q` tile once, then walks over `K`/`V` in tiles of 64:

```
for each K/V tile (only up to the diagonal: causal):
    s   = Q_tile · K_tileᵀ · scale          # 64×64 scores, in registers, never stored
    mask the future (key > query)
    online-softmax update of m, l, acc      # section 2
    acc += p · V_tile                       # tensor cores again (tl.dot)
O_tile = acc / l
```

- **GQA:** query head `h` reads KV head `h // 4`. Nothing is copied; four programs just read the same K/V.
- **Base 2:** `exp(x) = exp2(x · log₂e)`, and `exp2` is one hardware instruction (`MUFU.EX2`). The scale folds `log₂e` in.
- **Causal skipping:** tiles entirely in the future are never loaded, so causal attention does half the work.

Correctness against an FP32 reference ([correctness.md](results/correctness.md)), random BF16 inputs, lengths that aren't multiples of 64 on purpose:

| Kernel | B=1, T=64 | B=2, T=300 | B=1, T=1000 |
|---|---|---|---|
| naive (FP32 maths) | 7.7e-03 | 7.8e-03 | 7.8e-03 |
| PyTorch SDPA (BF16) | 9.6e-03 | 8.4e-03 | 8.8e-03 |
| **flash_prefill (ours)** | **9.6e-03** | **8.4e-03** | **8.8e-03** |

Ours matches PyTorch's SDPA to every printed digit. The remaining ~0.008 is the BF16 rounding of the output: a BF16 step is 2⁻⁷ of the value's power of two, so an output near ±2 can be off by up to ~0.008. The naive version, with FP32 maths and one rounding at the end, comes out a little lower.

## 4. Decode: one token against a long cache

During generation each new token's query (one row) attends to the **whole** KV cache of its sequence. There's almost no maths per byte: every K/V value is read once and used for 4 query heads (GQA). It's a bandwidth problem, like the weights in lesson 16.

`_decode_split_kernel` + `_decode_reduce_kernel`:

- **One program per (sequence, KV head, slice of the context).** The program handles all 4 query heads that share the KV head, padded to 16 rows so `tl.dot` can use the tensor cores: each K/V byte is read once.
- **Split-K ("flash decoding"):** at batch 1 there are only 8 KV heads, so one program per head would use 8 of GB10's 48 SMs. Splitting the context into slices gives every SM work. Each slice writes its partial output and its log-sum-exp, and a tiny second kernel combines them with the same rescaling as section 2, one level up.
- Correctness: max error **4.5e-04 to 5.8e-04** vs FP32 for batch 1-4, contexts up to 5,001 with different lengths per sequence, with and without splitting.

**A gotcha we hit:** the first version read the longest length with `int(lens.max())`. That one line forces the CPU to wait for the GPU (a sync) on every call: **2,345 µs per call instead of 31 µs**. Engines keep lengths on the CPU for exactly this reason, so `flash_decode` takes `max_len` as a plain integer.

## 5. Paged KV cache

The simplest engine gives each request one contiguous block of KV memory, as long as the longest allowed answer. Most requests are short, so most of that memory is reserved and empty. **Paging** (vLLM's PagedAttention) does what an OS does with RAM: fixed-size pages (16 tokens here) from a shared pool, plus a per-sequence **page table**. A sequence's pages can be anywhere.

In the kernel it's one extra load per token: `page = block_table[b, pos // 16]`, then `row = page · 16 + pos % 16`. `paged_cache` builds the pool with pages in **random** order, to show the kernel doesn't care. Same results as the contiguous cache (section 4).

[paged_sim.py](paged_sim.py) simulates a saturated server: 4,000 requests (median 1,026 tokens, p99 6,556, max allowed 32k) through 40 GB of Qwen3-8B KV memory (147,456 bytes per token, so 271k tokens), FIFO queue ([paged_sim.md](results/paged_sim.md)):

| Allocation | Concurrent requests | Memory holding real tokens | Reserved but empty | Free but unusable | Throughput |
|---|---|---|---|---|---|
| Contiguous, reserve the max (32k) | 8 | 7.4% | 89.2% | 3.4% | 1.0× |
| Contiguous, exact final length (needs to know the future) | 95 | 86.0% | 0.0% | 14.0% | 9.8× |
| **Paged, 16-token pages** | **110** | **99.2%** | 0.3% | 0.4% | **11.1×** |

- **Reserving the maximum wastes 89% of the memory**: 8 users where 110 fit.
- **Even exact-size blocks lose 14% to fragmentation**: free memory exists, but in holes too small for the next request. That happened 3,905 times in this run.
- **Pages waste at most 15 tokens per sequence** and can use any free page, so memory holds real tokens 99% of the time. More users at once means more tokens per second (lesson 26).

## 6. Timings

One attention layer (Qwen3-8B has 36), from [run.py](run.py).

Measured on an idle GPU. Times are per call for one layer; decode numbers are KV cache bytes read per second.

Prefill, batch 1, causal ([prefill.md](results/prefill.md)):

| Prompt tokens | naive | SDPA | ours | TFLOPS: SDPA / ours | ours vs SDPA |
|---|---|---|---|---|---|
| 512 | 2.2 ms | 0.05 ms | 0.06 ms | 41.9 / 34.9 | 83% |
| 1,024 | 8.4 ms | 0.15 ms | 0.20 ms | 56.1 / 43.7 | 78% |
| 2,048 | 32.7 ms | 0.50 ms | 0.71 ms | 69.0 / 48.7 | 71% |
| 4,096 | 130.1 ms | 1.73 ms | 2.52 ms | 79.2 / 54.5 | 69% |
| 8,192 | (too big) | 6.59 ms | 9.73 ms | 83.5 / 56.5 | 68% |

Decode, one new token per sequence ([decode.md](results/decode.md)), KV read GB/s (lesson 16 measured a read bandwidth of 245 GB/s, and 261 GB/s in a re-run):

| Batch × context (KV size) | naive | SDPA | ours, 1 split | ours, split-K | ours, paged |
|---|---|---|---|---|---|
| 1 × 1k (4.2 MB) | 11.5 | 258.0 | 140.5 | 134.6 | 134.5 |
| 1 × 4k (16.8 MB) | 9.2 | **627.7** | 171.1 | **520.5** | 520.2 |
| 1 × 16k (67 MB) | 9.0 | 237.7 | 135.7 | 241.8 | 232.2 |
| 1 × 32k (134 MB) | 8.7 | 237.6 | 137.7 | 240.1 | 239.5 |
| 4 × 1k (16.8 MB) | 8.9 | **680.7** | 490.2 | 536.2 | 524.5 |
| 4 × 32k (537 MB) | 8.7 | 252.4 | 240.9 | 244.5 | 242.8 |
| 16 × 1k (67 MB) | 8.6 | 231.2 | 231.7 | 234.5 | 223.9 |
| 16 × 32k (2.1 GB) | 8.3 | 246.6 | 242.9 | 244.0 | 241.4 |

Time per call at batch 1, 32k context: naive 15.5 ms, SDPA 565 µs, ours 1 split 974 µs, split-K 559 µs, paged 561 µs.

![attention](results/attention.png)

### What you're seeing

1. **Never materializing `S` is worth 50-80×.** At 4k tokens the naive version takes 130 ms; ours takes 2.5 ms and SDPA 1.7 ms. Naive stays at ~1 TFLOPS at every length: it's limited by moving the FP32 score matrix around, not by maths.
2. **Prefill is compute-bound, and ours reaches 68-83% of PyTorch's kernel.** SDPA climbs to 83.5 TFLOPS at 8k; ours flattens at ~56. Most likely that's tuning, not the idea: we use one fixed tile size (64 × 64, 4 warps, 2 stages) with no autotuning. SDPA at 8k gets within a few percent of a plain BF16 matmul (84-90 TFLOPS, lesson 04), even with the softmax (exp, max, rescale) squeezed between its two matmuls: long prompts give the tensor cores enough work to hide it.
3. **Decode is bandwidth-bound: everything big lands at 230-250 GB/s,** the read bandwidth from lesson 16 (245-261 GB/s over two runs), for SDPA and for our split-K and paged kernels (1 split at batch 1 is the exception, point 5). Once the KV cache is large, nobody can beat the memory.
4. **Above ~265 GB/s (lesson 02's best read) is the L2 cache, not a faster kernel.** SDPA reads a 16.8 MB cache at 628-681 GB/s, and our split-K at 520-536 GB/s. GB10's L2 is 24 MiB (25.2 MB, lesson 01), so a 16.8 MB cache stays in L2 between the repeated calls of the benchmark. At 67 MB and up it no longer fits and every method drops back to DRAM speed. In a real model this effect mostly disappears: 36 layers each have their own KV cache, so by the next call to layer 0 the other 35 layers' caches and all the weights have gone through L2.
5. **Split-K matters at batch 1.** With one split, batch 1 has only 8 programs (one per KV head) for 48 SMs: 136-171 GB/s, **1.7-1.8× slower** than split-K at 16-32k context (3× at 4k, where L2 also helps split-K). Split-K matches SDPA at long context (559 vs 565 µs at 32k). At batch 4 and 16 there are already 32-128 programs, and splitting changes little (0-9%).
6. **Paging costs almost nothing:** within 0-5% of the contiguous split-K kernel everywhere (worst: batch 16 × 1k, 224 vs 235 GB/s), even with pages in random order. Each token's 128 values for one head are 256 contiguous bytes, so a page-table jump between tokens doesn't break up the memory reads. The 11× throughput of section 5 comes for a few percent of kernel speed.
7. **Small contexts are launch-bound.** At 1k context, batch 1, our decode takes ~31 µs against SDPA's 16 µs: two kernel launches from Python (~31 µs of CPU time, section 4) for 4.2 MB of data. Engines capture the decode step in a CUDA graph (lesson 16) to remove exactly this. Naive decode stays at ~9 GB/s: it copies K and V 4× for GQA (`repeat_interleave`) and converts everything to FP32 first.

## Go deeper

- **FlashAttention 2 and 3:** FA2 reorders the loops so each warp owns query rows (what our kernel does). FA3 uses Hopper's `wgmma` and TMA with warp specialization. GB10 (`sm_121`) has neither, so FA2-style `mma.sync` kernels are the right design here (lessons 11-12).
- **The backward pass** recomputes `S` tile by tile from `Q`, `K` and the saved `m`, `l` instead of storing `P`: the same trick, one more time. It's what makes long-context training fit.
- **FP8 KV cache:** store K and V in FP8 (with a scale per head) and dequantize in the decode kernel's load. Half the bytes, so ~2× faster decode at long context (→ 06.10). Try it: cast `k_pool`/`v_pool` to `float8_e4m3fn` and multiply by a scale after `tl.load`.
- **Prefix sharing:** with a page table, two requests with the same system prompt can point at the same pages (vLLM's prefix caching, SGLang's RadixAttention). The simulation counts every request's prompt separately; shared prompts would raise the 110 further.
- **Paper:** Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (2023); Dao, "FlashAttention-2" (2023).
