# 02 · The roofline: memory vs maths

**Goal:** measure the two limits of every GPU program, and see which one controls LLMs.

```bash
uv run -q lessons/02-roofline/roofline.py
```

## Two speeds

Every GPU program does two things: it **moves bytes** between memory and the SMs, and it **does maths** on them. The chip has a top speed for each:

| Limit | GB10 measured | NVIDIA spec |
|---|---|---|
| Memory bandwidth | **~217 GB/s** | 273 GB/s (in practice you reach 75-85% of spec) |
| BF16 tensor-core maths | **~87 TFLOPS** | not published |

Results: [bandwidth.md](results/bandwidth.md), [matmul_sweep.md](results/matmul_sweep.md).

Whichever limit you hit first sets your speed. The deciding number is **arithmetic intensity**: how many FLOPs you do per byte you move.

```
ridge point = peak FLOPS / peak bandwidth = 87e12 / 217e9 ≈ 400 FLOP per byte
```

- Below about 400 FLOP/byte the GPU is waiting for **memory**.
- Above about 400 FLOP/byte it is waiting for **maths**.

## The experiment: one LLM layer, growing batch

`y = x @ W`, where `W` is an 8192×8192 BF16 weight matrix (128 MB, about the size of one layer of a 70B model) and `x` holds **M tokens**.

![roofline](results/roofline.png)

| M (tokens) | time | TFLOPS |
|---|---|---|
| 1 | 637 µs | 0.2 |
| 16 | 618 µs | 3.5 |
| 64 | 628 µs | 13.7 |
| 256 | 841 µs | 40.8 |
| 8192 | 12,624 µs | 87.1 |

**1 token and 64 tokens take the same time.** The GPU has to read all 128 MB of `W` either way. Reading takes ~620 µs, and the maths for 64 tokens hides inside that time.

That is the most important fact for running LLMs:

- **Chatting with one user** (decode, 1 token at a time) is **memory-bound**. Speed ≈ bandwidth / model size. The tensor cores sit about 99% idle.
- **Reading your prompt** (prefill, thousands of tokens at once), **serving many users together** (batching), and **training** are **compute-bound**, so tensor-core TFLOPS matter.

So for one user on a Spark:

```
max tokens/s ≈ 217 GB/s / bytes of weights read per token
  70B dense model in BF16  (140 GB)  -> doesn't fit
  70B dense model in FP8   (70 GB)   -> ~3 tok/s
  70B dense model in NVFP4 (~38 GB)  -> ~5.7 tok/s
  MoE with 3B active params, NVFP4 (~1.7 GB read per token) -> ~100+ tok/s
```

This is why **quantization (Part 7) makes chat faster on a Spark**: fewer bytes per weight means fewer bytes to read per token. It's also why MoE models (only a few "experts" active per token) run so well on it.

## Go deeper

- **Why the copy test measures both read and write:** `dst.copy_(src)` reads 4 GiB and writes 4 GiB, so we count 8 GiB. The `sum` test only reads.
- **Why 75-85% of spec:** DRAM loses time switching rows and between reads and writes, and the memory controller needs many requests in flight. Nobody reaches 100%.
- **Why the dots bend before the ridge:** near M = 256-1024 the matmul kernel isn't perfectly efficient at either limit. cuBLAS picks different tile shapes for different M.
- **Roofline model:** the original paper is Williams, Waterman and Patterson (2009), *"Roofline: an insightful visual performance model"*. Nsight Compute (lesson 13) draws a roofline for any kernel you profile.
