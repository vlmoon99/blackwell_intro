# 23 · An inference engine from scratch: decode loop, KV cache, sampling

**Goal:** stop treating vLLM as a black box. Write a complete Qwen3-8B inference engine in ~200 lines of plain PyTorch, prove it computes the same model as Hugging Face transformers, then time the three ways to run a decode loop and the two phases of every request (prefill and decode) against the napkin maths of lessons 06.10 and 16. Finish with sampling: the few lines that turn logits into the token you see.

```bash
uv run -q --with safetensors --with transformers lessons/23-inference-from-scratch/check.py   # correctness, ~3 min
uv run -q --with safetensors --with transformers lessons/23-inference-from-scratch/run.py     # timings + sampling, ~5 min, idle GPU
```

Files: [engine.py](engine.py) (the model and the decode loop), [sampling.py](sampling.py) (one function per sampling rule), [check.py](check.py) (vs transformers), [run.py](run.py) (timings and the sampling demo). transformers is used only for the tokenizer and as the reference.

## 1. The model in one file

Qwen3-8B is 36 identical blocks between an embedding table and an output layer (`lm_head`). One block ([engine.py](engine.py), `Qwen3.block`):

```
h = RMSNorm(x)
q, k, v = h @ W_qkv                      one fused matmul (q, k, v read the same input)
q, k = RMSNorm per head (Qwen3's q_norm / k_norm), then RoPE (rotate pairs by position, → 06.01)
write k, v into the KV cache at this position
x = x + Attention(q, cache_k, cache_v) @ W_o      32 query heads share 8 K/V heads (GQA)
h = RMSNorm(x)
gate, up = h @ W_gate_up                 one fused matmul
x = x + (silu(gate) * up) @ W_down       SwiGLU MLP
```

Weights are read straight from the `.safetensors` files into GPU tensors. The only library call that isn't a matmul or an elementwise op is `torch.nn.functional.scaled_dot_product_attention`; lesson 24 writes that one by hand.

### Is it the same model?

[check.md](results/check.md): three prompts, our logits vs transformers' on every position, then 32 greedy tokens.

| Prompt | Max \|logit diff\| | Mean \|logit diff\| | Top-1 agree | Max KL (nats) | Greedy 32 tokens identical |
|---|---|---|---|---|---|
| `The capital of France is` | 0.375 | 0.054 | 100% | 1.4e-3 | 32 / 32 |
| `def fibonacci(n):` | 0.219 | 0.031 | 100% | 4.5e-4 | 32 / 32 |
| `In one sentence, what does a GPU tensor core do?` | 0.000 | 0.000 | 100% | 0 | 32 / 32 |

Same tokens, and logits equal up to BF16 rounding. On the 12-token prompt the two are bit-identical; on the 5-token ones they differ slightly, most likely because different matrix shapes make cuBLAS pick kernels that sum in a different order (→ 06.07: BF16 addition isn't associative).

The three decode modes of section 2, given the same tokens (teacher forcing) and compared with one plain forward pass over the whole sequence: max logit difference 0.6-1.0, top-1 agreement **98-99%** (no cache 99%, KV cache 98%, CUDA graph 99%). That's the same BF16 effect again: decoding one token at a time runs different kernels than processing the whole sequence at once.

> **Two CUDA-graph bugs, and how they hid.** (1) Capturing a graph really *runs* the step, and the first version did that at position 0: it silently overwrote the prompt's first cached K/V. The fix: warm up on the last cache slot, which nothing reads before writing it. (2) `graph_step` built the mask from a tensor `ar = torch.arange(bucket)` that only lived inside the function. A CUDA graph stores raw memory **addresses**, not Python objects; once `graph_step` returned, Python freed `ar`, and the next allocation could reuse that memory, so later replays read a garbage mask. Our first check passed **by luck** (nothing had reused the memory yet); generations that drifted into "the of the of the" were blamed on BF16 noise. It was found later, while lesson 27 reused the engine. The fix is one line: `step.keep_alive = (ar, tok, pos, g, out, run)`, so every tensor the graph reads lives as long as the step does. The lesson: a CUDA graph is a recording of addresses; anything it reads must stay alive and stay put, and a fast path is only tested once it has been compared token by token with the slow one, many times.

## 2. Three decode loops

Producing token *n+1* needs attention over all *n* earlier tokens.

| Mode | Work per new token | What it keeps |
|---|---|---|
| **No cache** | re-run the model over all *n* tokens: O(n) matmul rows, O(n²) attention | nothing |
| **KV cache** | run the model on 1 token; attention reads the stored K, V of the *n* earlier ones | K and V of every token, every layer |
| **KV cache + CUDA graph** | the same, but the hundreds of kernel launches of one step are recorded once and replayed as one | a fixed-shape step |

The KV cache costs memory: **2 (K and V) × 36 layers × 8 KV heads × 128 dims × 2 bytes = 144 KiB per token** in BF16. A 4,096-token conversation holds 604 MB, a 32k one 4.8 GB, per user. Thanks to GQA it's 4× less than with 32 KV heads.

The bound for one decode token (lesson 16): every weight is read once, plus the KV cache so far, at 245 GB/s (lesson 16's first run; its re-run measured 261 GB/s, which would make every bound below ~6% shorter and every "% of bound" ~6% lower):

```
weights read per token = 6.95 B block params + 0.62 B lm_head = 7.57 B × 2 bytes = 15.1 GB   (embedding: one row)
bound = (15.1 GB + 144 KiB × context) / 245 GB/s = 61.8 ms at context 0  →  16.2 tok/s
```

![decode](results/decode.png)

[decode.md](results/decode.md), one new token at batch 1, BF16:

| Context | No cache | KV cache | KV cache + CUDA graph | Bound (bytes ÷ 245 GB/s) | Graph: % of bound | KV cache read |
|---|---|---|---|---|---|---|
| 128 | 98 ms (10.2 tok/s) | 76.9 ms (13.0) | **73.6 ms (13.6)** | 61.9 ms | **84%** | 19 MB |
| 512 | 153 ms (6.6) | 77.1 ms (13.0) | 75.0 ms (13.3) | 62.1 ms | 83% | 76 MB |
| 1,024 | 278 ms (3.6) | 77.7 ms (12.9) | 76.1 ms (13.1) | 62.4 ms | 82% | 151 MB |
| 2,048 | 597 ms (1.7) | 78.3 ms (12.8) | 78.1 ms (12.8) | 63.0 ms | 81% | 302 MB |
| 4,096 | 1,202 ms (**0.8**) | 79.6 ms (12.6) | 82.0 ms (12.2) | 64.2 ms | 78% | 604 MB |
| 128, graph captured for a 4,096-slot bucket | | | 82.0 ms (12.2) | 61.9 ms | 76% | 604 MB |

vLLM runs the same BF16 model at 14.0-14.7 tok/s single stream (lessons 18-19): our 200-line engine reaches **13.6**.

### What you're seeing

1. **Without a cache, every token costs a whole prompt.** At 128 tokens of context the recompute (98 ms) is only 1.3× a cached step, because processing 129 tokens reads the weights once, like one token does (section 3). But the attention and matmul work grows with the context, and at 4k it's 1.2 s per token: **0.8 tok/s, 15× slower** than with the cache, and getting worse with every token.
2. **With a KV cache, context barely matters**: 76.9 → 79.6 ms from 128 to 4,096 tokens. Each step still reads the 15.1 GB of weights; the KV cache at 4k adds 604 MB (4%). The time follows the bytes again, at 80-84% of the bound.
3. **The CUDA graph helps little here: 3.3 ms at 128 tokens, 1.6 ms at 1k, nothing at 2k.** A step is ~75 ms of memory traffic, and launching its few hundred small kernels costs a few ms of that. Graphs matter when steps are short: small models, FP4 weights (a ~20 ms step, lesson 16), or big batches of tiny decode steps.
4. **At 4k the graph is slower than eager** (82.0 vs 79.6 ms). Our graph reads a fixed-size cache window (context + 64 slots) through a masked attention kernel, while the eager step reads exactly the used slots with an unmasked one.
5. **Fixed shapes cost bandwidth**: the same 128-token context, but with a graph captured for 4,096 slots, reads the whole 604 MB window every step and loses 11% (82.0 vs 73.6 ms). Real engines capture one graph per size bucket and use paged attention kernels that read only the blocks a sequence really uses (lesson 24).
6. **The last 16% to the bound** is where vLLM's extra polish goes: fused norms and rotary kernels, attention kernels tuned for one-token queries, and fewer, larger kernels per step.

## 3. Prefill vs decode

A request has two phases. **Prefill** runs the whole prompt through the model in one pass: each weight is read once and used for every prompt token, like a big batch. **Decode** then makes one token per pass: each weight is read once for *one* token. Same model, opposite bottlenecks (lesson 02's roofline).

[prefill.md](results/prefill.md):

| Prompt tokens | Time | Tokens/s | TFLOPS | % of lesson 02's BF16 matmul peak (87.1) | Attention share of FLOPs |
|---|---|---|---|---|---|
| 128 | 98.5 ms | 1,299 | 18.1 | 21% | 0.3% |
| 512 | 155 ms | 3,303 | 46.4 | 53% | 1.1% |
| 1,024 | 275 ms | **3,720** | **52.8** | **61%** | 2.1% |
| 2,048 | 592 ms | 3,461 | 50.2 | 58% | 4.2% |
| 4,096 | 1,207 ms | 3,395 | 51.3 | 59% | 8.0% |

The % column uses 87.1 TFLOPS, lesson 02's first run. Its re-run peaked at 97.5 TFLOPS; against that the percentages are ×0.89 (1,024 tokens: 54%).

Compare one decode token: ~75 ms for **1** token, about 0.2 TFLOPS. Prefill of 1,024 tokens takes 275 ms for **1,024** tokens at 52.8 TFLOPS: **~270× more tokens per second** on the same chip with the same weights.

1. **Short prompts are still memory-bound.** 128 prompt tokens take 98.5 ms, barely more than one decode token (75 ms): reading 15 GB of weights dominates, and the maths for 128 tokens fits inside that time. That's lesson 02's roofline: below a few hundred tokens per weight read, bandwidth sets the speed.
2. **From ~512 tokens on, prefill is compute-bound**, at 50-53 TFLOPS: ~60% of lesson 02's first-run peak (87.1), ~53% of its re-run peak (97.5). The rest goes to the non-matmul work (norms, RoPE, attention, activation functions) and to matrix shapes smaller than lesson 02's ideal squares.
3. **Attention grows as T².** At 4k tokens it's 8% of the FLOPs, doubling with every doubling of the prompt; at 32k it would dominate. That's what FlashAttention (lesson 24) is for.

This split is why serving engines treat the phases differently (lesson 26): prefill wants big chunks of prompt to keep the tensor cores busy, decode wants many users in one batch so each weight read serves many tokens.

## 4. Sampling: from logits to a token

The model outputs one number (logit) per vocabulary entry: 151,936 of them. Everything after that is a few lines in [sampling.py](sampling.py):

| Rule | What it does | One line |
|---|---|---|
| greedy | always the most likely token | `logits.argmax()` |
| temperature *t* | sharpen (*t* < 1) or flatten (*t* > 1) the distribution (→ 06.04) | `logits / t` |
| top-k | only the *k* most likely tokens | mask everything below the *k*-th |
| top-p (nucleus) | the smallest set whose probabilities sum to *p* | sort, cumulative sum, mask the tail |
| min-p | tokens at least *p* × as likely as the top one | adapts to how sure the model is |
| repetition penalty | make already-used tokens less likely | divide their positive logits by the penalty |
| constrained | only tokens that keep the output valid | `logits + mask` with −∞ for the rest |

Next-token distribution after each rule ([sampling.md](results/sampling.md)):

| Setting | "The capital of France is": entropy | tokens left | top token | "Once upon a time, there was a": entropy | tokens left | top token |
|---|---|---|---|---|---|---|
| greedy | 0 | 1 | ' Paris' 1.00 | 0 | 1 | ' young' 1.00 |
| temperature 0.7 | 0.88 | all 151,936 | ' Paris' 0.81 | 3.01 | all | ' young' 0.34 |
| temperature 1.0 | 2.56 | all | ' Paris' 0.53 | 5.23 | all | ' young' 0.14 |
| temperature 1.5 | 7.41 | all | ' Paris' 0.13 | 8.49 | all | ' young' 0.03 |
| top-k 50 | 1.92 | 50 | ' Paris' 0.57 | 3.23 | 50 | ' young' 0.20 |
| top-p 0.9 | 1.77 | 32 | ' Paris' 0.59 | 4.48 | 636 | ' young' 0.15 |
| min-p 0.1 | 0.48 | 2 | ' Paris' 0.82 | 2.21 | 12 | ' young' 0.29 |

### What you're seeing

1. **Temperature alone never removes a token.** At 1.0 every one of the 151,936 tokens can still be drawn, and at 1.5 the right answer drops to 13%: the long tail of junk adds up. That's why temperature is always combined with a cut-off rule.
2. **Top-k is blind to context**: 50 candidates whether the answer is obvious or wide open. **Top-p and min-p adapt**: top-p keeps 32 tokens for the capital question and 636 for the story; min-p keeps 2 and 12. Min-p cuts hardest when the model is sure.
3. **Base models plus base rates.** " a" at 10-18% after "The capital of France is" isn't a wrong answer, it's the start of "a city…". The sampler can't tell; that's the model's job.
4. **Samples** ([samples.md](results/samples.md)): greedy starts a fine story ("a young man who wanted to become a great artist"); temperature 0.7 drifts into the wolf-goat-cabbage puzzle, a phrase the model has seen many times; temperature 1.5 gets odd ("planting cabbages to make a profit… adapted to survive").
5. **Constrained decoding is just a mask.** "Is Paris the capital of Germany? Answer (Yes or No):" gives P(' No') = 0.833 freely, with 16.5% spread over other tokens (newlines, "No" without a space, …). Allowing only ' Yes' / ' No' makes it 0.997 vs 0.003, with no way to answer anything else. JSON mode and tool calls work the same way, with a grammar deciding the mask at every step.

This is the part of an LLM a "harness" controls directly: the model proposes a distribution, the sampler and its masks decide.

## Go deeper

- **Batching:** `engine.forward` already takes `[B, T]`; the cache has a batch dimension. Lesson 26 batches many users and measures the throughput curve.
- **Why `index_copy_` in graph mode:** a CUDA graph can't take a Python integer that changes, so the position lives in a GPU tensor and the cache write uses it as an index.
- **Speculative decoding** (lesson 27) uses the same `forward(ids, cache, pos0)` with several tokens at once: a small model guesses k tokens, the big one checks all k in one pass.
- **Try it:** swap `torch.bfloat16` for FP8 weights with `torch._scaled_mm` (lesson 16) in `block` and watch the decode bound move.
