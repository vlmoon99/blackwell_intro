# 26 · Batching and throughput: prefill vs decode, concurrency curves

**Goal:** find out how many people one Spark can serve, and why. Predict tokens/s vs number of users with the napkin maths of 06.10, measure the real curve in vLLM for BF16, FP8 and NVFP4, then look at the two things that end the party: **the KV cache** (every user's private memory) and **prefill** (a long new prompt stalls everyone already chatting).

```bash
uv run -q lessons/26-batching-throughput/napkin.py            # step 1: predictions (CPU, instant)
hf download Qwen/Qwen3-8B-FP8 && hf download nvidia/Qwen3-8B-NVFP4
uv run -q lessons/26-batching-throughput/run.py --smoke       # 3 min: checks the plumbing with Qwen3-0.6B
uv run -q lessons/26-batching-throughput/run.py               # step 2+3: ~30 min, one vLLM container per run
```

[worker.py](worker.py) runs inside the vLLM container (one model or config per process); [run.py](run.py) starts the containers one after another, reads the KV cache size from vLLM's log and draws the plots. Run nothing else on the GPU meanwhile: vLLM's start-up memory check fails if another process allocates or frees memory while it profiles (unified memory, lesson 01).

## 1. The napkin model

One **decode step** gives every running user one new token. For that the GPU has to:

| Work per step | Grows with | Qwen3-8B |
|---|---|---|
| read every weight once | nothing (shared by the whole batch, lesson 16) | 15.1 / 8.3 / 5.2 GB (BF16 / FP8 / NVFP4, incl. the BF16 `lm_head`) |
| read each user's KV cache | users × context | 2 × 36 layers × 8 KV heads × 128 × 2 bytes = **144 KiB per token** |
| 2 FLOPs per weight per user | users | 15.1 GFLOP per user (+ attention: 4 × 36 × 4096 × context) |

Step time ≈ max(bytes ÷ 245 GB/s, FLOPs ÷ peak), with the peaks from lesson 04's first run (84 / 166 / 296 TFLOPS; its re-run measured 90 / 182 / 324) and lesson 16's first bandwidth measurement (its re-run: 261 GB/s). Tokens/s for everyone = users ÷ step time. Full table: [napkin.md](results/napkin.md).

![napkin](results/napkin.png)

Context 1,024 tokens:

| Users | BF16 step | BF16 tok/s (all) | NVFP4 step | NVFP4 tok/s (all) |
|---|---|---|---|---|
| 1 | 62 ms | 16 | 22 ms | 46 |
| 8 | 67 ms | 120 | 26 ms | 306 |
| 32 | 81 ms | 393 | 41 ms | 782 |
| 128 | 141 ms | 911 | 100 ms | 1,279 |
| 256 | 219 ms | 1,167 | 179 ms | 1,430 |

### What the napkin says ([napkin_limits.md](results/napkin_limits.md))

1. **The first users are almost free.** Going from 1 to 8 users makes a step only 7% (BF16) to 20% (NVFP4) slower: the weights are read once for all of them. Throughput grows ~7×.
2. **Then the KV cache takes over.** At 1k context each user adds 151 MB to read per step. Once users × 151 MB passes the weight bytes, users cost more than the model: at **100 users for BF16, 55 for FP8, only 34 for NVFP4**. At 4k context it's 25 / 14 / 9 users.
3. **With a BF16 KV cache, decode never becomes compute-bound.** Each extra user brings 151 MB of reads (0.62 ms at 245 GB/s) but only 15 GFLOP of maths (0.18 ms in BF16). The bytes always win. Only for short contexts (≤ ~300 tokens in BF16) does the maths per user cost more than its KV reads.
4. **So every format hits the same ceiling.** As users → ∞, the shared weights stop mattering and throughput → bandwidth ÷ (KV bytes per user): **~1,620 tok/s at 1k context, ~405 at 4k**, for BF16, FP8 and NVFP4 alike. 4-bit weights win big at 1-32 users and little at 256. The lever for many users is the **KV cache**: FP8 KV halves it and doubles the ceiling (Go deeper).
5. **Memory caps users before the ceiling.** At `gpu_memory_utilization 0.45` (~55 GiB) the napkin fits 64 BF16 / 76 FP8 / 81 NVFP4 users at 4k context ([napkin_capacity.md](results/napkin_capacity.md)). Smaller weights leave more room for KV, but the gain is modest because 4k tokens × 144 KiB = 604 MB per user.

Check against what we already measured: lesson 19's 32-user test (128-token prompt + 256 new tokens, ~256 tokens of context on average) gives NVFP4 1,100 tok/s (napkin: 1,230, 89%) and BF16 398 tok/s (napkin: 481, 83%).

## 2. Measured: the concurrency curve

vLLM, N users at once, each with a 512-token prompt and 256 new tokens (`ignore_eos`), prefix caching off. Prefill and decode are separated: one run with `max_tokens=1` times the first token for the whole batch, a second run with fresh prompts and 256 tokens times everything; the difference is 255 decode steps. Full table: [curve.md](results/curve.md).

| Users | BF16 step | BF16 tok/s (all) | FP8 step | FP8 tok/s (all) | NVFP4 step | NVFP4 tok/s (all) | NVFP4 tok/s per user |
|---|---|---|---|---|---|---|---|
| 1 | 71.8 ms | 13.9 | 44.2 ms | 22.6 | 25.4 ms | 39.4 | 39.5 |
| 8 | 70.4 ms | 114 | 45.9 ms | 174 | 25.2 ms | 317 | 39.6 |
| 32 | 88.1 ms | 363 | 52.6 ms | 608 | 32.5 ms | 985 | 30.8 |
| 128 | 134.1 ms | 955 | 100.3 ms | 1,277 | 57.6 ms | 2,222 | 17.4 |
| 256 | 209.0 ms | 1,225 | 171.8 ms | 1,490 | 92.6 ms | **2,765** | 10.8 |

**First, one surprise in the setup:** NVIDIA's NVFP4 checkpoint also quantizes the **KV cache to FP8**. Its `hf_quant_config.json` says `"kv_cache_quant_algo": "FP8"`, and vLLM's log says `kv_cache_dtype=fp8_e4m3`. The BF16 and FP8 (Qwen) checkpoints run with a BF16 KV cache (`auto`). So the NVFP4 row stores 72 KiB per token instead of 144. The dashed napkin lines and [vs_napkin.md](results/vs_napkin.md) use each run's real KV cache size, at the average decode context of 640 tokens (512 prompt + 128 generated on average).

![curve](results/curve.png)

### What you're seeing

1. **The napkin model holds within 77-93% everywhere.** Measured ÷ napkin tokens/s ([vs_napkin.md](results/vs_napkin.md)):

   | | 1 user | 2-16 users | 32-128 users | 256 users |
   |---|---|---|---|---|
   | BF16 | 0.86 | 0.91-0.93 | 0.83-0.85 | 0.77 |
   | FP8 | 0.77 | 0.81 | 0.83-0.88 | 0.77 |
   | NVFP4 | 0.84 | 0.89-0.90 | 0.80-0.84 | 0.76 |

   Two inputs (bytes ÷ 245 GB/s) predict the shape of every curve and the size of every gap between formats.
2. **The first users really are free.** From 1 to 8 users the step time doesn't change (BF16 71.8 → 70.4 ms, NVFP4 25.4 → 25.2 ms), and throughput grows 8×. Per-user speed stays at ~40 tok/s for NVFP4 up to 8 users, then falls to 31 at 32, 17 at 128 and 11 at 256: each user pays for everyone else's KV cache.
3. **One user is slower than two, like in lesson 16.** BF16 takes 71.8 ms for 1 user and 67.4 ms for 2: at batch 1 the GEMV-style kernels don't keep enough bytes in flight (lesson 16, point 3: our linear layers alone took 72.0 ms at M=1 and 58.1 at M=4). The napkin ratio dips to 0.86 at 1 user for the same reason.
4. **FP8 at 1 user is the weakest point (77%), and that's the kernel.** Qwen's FP8 checkpoint is *block-scaled* (`weight_block_size: [128, 128]`), and vLLM runs it with `DeepGemmFp8BlockScaledMMKernel`. In lesson 21's shootout the per-tensor/per-channel FP8 checkpoints (ModelOpt, llm-compressor) decode at 25.0-25.6 tok/s for 1 user vs 23.1 for this one, on the same bytes.
5. **At many users all three fall to ~77%, and per-user cost is ~1.4-1.5× the napkin's.** From 128 to 256 users each extra user adds 0.59 ms per step for BF16 (napkin: 0.39 ms to read its KV cache; its 0.18 ms of maths overlaps) and 0.27 ms for NVFP4 (napkin: 0.19 ms with the FP8 KV cache). The extra cost per user is likely the attention kernel reading the paged KV cache (16-token pages) at well under 245 GB/s, plus per-request scheduling and sampling over a 152k-token vocabulary. Not measured here; lesson 24's paged decode kernel is the place to check.
6. **NVFP4 pulls *away* at many users, against napkin point 4, because of its FP8 KV cache.** At 256 users NVFP4 does 2,765 tok/s vs BF16's 1,225 (2.3×). With equal KV caches the napkin predicts the gap shrinking toward 1×; halving the KV bytes doubles the ceiling instead. Lesson 21 shows the same at 32 users: NVIDIA's NVFP4 (FP8 KV) 1,100 tok/s vs 990-1,004 for the ModelOpt and llm-compressor NVFP4 checkpoints (BF16 KV). With many users, the KV cache format matters more than the weight format.
7. **Prefill is compute-bound, as predicted.** The whole batch's first token (256 users × 512 tokens = 131k tokens, 1.98 PFLOP) takes 25.2 s in BF16 (**79 TFLOPS, 87% of lesson 04's 90**), 17.2 s in FP8 (115 TFLOPS, 63% of 182) and 12.0 s in NVFP4 (165 TFLOPS, 51% of 324). Time to first token grows linearly with users at every size: prefill gets no batching discount.

**Consistency with lessons 19 and 21:** their 32-user test used 128-token prompts (about 256 tokens of context on average) and counted prefill in the total. Here (512-token prompts, 640 context) the comparable "incl. prefill" numbers are lower: BF16 318 vs 398, NVFP4 838 vs 1,100. Both effects point the same way: 2.5× more KV bytes per user and a 4× longer prefill.

## 3. Prefill vs decode: one long prompt stalls everyone

Prefill and decode share each step. A new 4,096-token prompt needs 4,096 × 15 GFLOP = 62 TFLOP of maths, ~0.75 s at BF16 peak. If it's done in one step, the 16 users already chatting get no token for 0.75 s. **Chunked prefill** splits it: `max_num_batched_tokens` caps the tokens per step, so every step does a slice of the prompt *plus* one token for every decoding user.

The test ([worker.py](worker.py), `interference`): 16 users decode, the engine is stepped by hand and every step is timed; at step 60 a 4,096-token prompt arrives. Three caps: 8,192 (the whole prompt in one step), 2,048 and 512.

| Max tokens per step | Normal step | Longest step while prefilling | Steps until the newcomer's first token | ms until its first token |
|---|---|---|---|---|
| 8,192 (whole prompt at once) | 68.9 ms | **879 ms** | 1 | 951 |
| 2,048 | 68.8 ms | 471 ms | 3 | 1,077 |
| 512 | 68.8 ms | **134 ms** | 9 | 1,182 |

![interference](results/interference.png)

### What you're seeing

1. **Without chunking, 16 users freeze for 0.88 s.** The napkin: 4,096 × 15.1 GFLOP = 62 TFLOP ÷ 90 TFLOPS (lesson 04) = 0.69 s, plus one normal 69 ms decode step = 0.75 s. Measured 0.88 s (86% of the napkin speed). Someone reading a stream at 14 tokens/s sees it stop for 12 tokens' worth of time.
2. **Chunks of 512 cut the stall 6.6× (to 134 ms, 2× a normal step).** Each step now carries a 512-token slice (7.7 TFLOP, ~92 ms at peak) plus the 16 decodes. 134 ms is less than 92 + 69: decoding 16 tokens and prefilling a slice share the same weight reads, which is exactly why mixing them in one step works.
3. **The newcomer pays for it, but not much.** Its first token comes after 951 ms unchunked, 1,182 ms with 512-token chunks (+24%). Every slice re-reads all the weights and carries the 16 decodes, so smaller slices waste a little more.
4. **That's the knob in production:** `max_num_batched_tokens` trades the newcomer's time to first token against everyone else's smoothness. vLLM's default here is 8,192 (its log: `Chunked prefill is enabled with max_num_batched_tokens=8192`), which is "no chunking" for prompts under 8k: a deliberate choice for throughput, not for streaming comfort.

## 4. The capacity limit

How many 4k-token users fit, from the KV cache vLLM actually allocated (its log says `GPU KV cache size: N tokens`) at `gpu_memory_utilization 0.45`:

| Format | KV cache | Weights (vLLM) | KV cache tokens (vLLM) | Users at 4,096 tokens | Napkin |
|---|---|---|---|---|---|
| BF16 | BF16 | 15.3 GiB | 262,608 | 64 | 64 |
| FP8 | BF16 | 8.9 GiB | 313,024 | 76 | 76 |
| NVFP4 | **FP8** | 6.0 GiB | **681,600** | **166** | 81 with a BF16 KV cache, 162 with FP8 |

The napkin's capacity formula (0.45 × 121.6 GiB − weights − 3 GiB overhead, ÷ bytes per token) lands on vLLM's numbers to within 2.5%. Shrinking the weights from BF16 to NVFP4 buys only 19% more users (64 → 76 → 81 with a BF16 KV cache), because the weights are a small part of the budget. Halving the KV cache doubles them.

**Why it matters:** past this point vLLM queues new requests (or preempts running ones), so the measured tokens/s stops growing no matter how many users you send. Raising `gpu_memory_utilization` buys more users, but on a Spark that memory is the same RAM the OS and other programs use (lesson 01).

## Go deeper

- **FP8 KV cache everywhere:** `kv_cache_dtype="fp8"` in vLLM does for any checkpoint what NVIDIA's NVFP4 checkpoint does by default (sections 2 and 4): twice the users, a higher ceiling. Its quality cost is part of what lessons 19 and 21 measured for `nvfp4-nvidia`. To separate the two effects, run the harness on one NVFP4 checkpoint with `kv_cache_dtype` `auto` vs `fp8` (models.json takes `"vllm": {"kv_cache_dtype": "fp8"}`).
- **GQA already did this once:** with 32 KV heads instead of 8, the KV cache would be 576 KiB per token and the ceiling 4× lower. Architecture choices (GQA, MLA in DeepSeek, sliding windows) are KV-cache optimizations.
- **MoE:** a mixture-of-experts model reads only its active experts' weights per token, but with many users the batch touches most experts, so the "shared weights" term grows back toward the full model size (Part 10, Qwen3.6-35B-A3B).
- **Prefill is the compute-bound half:** time to first token ≈ prompt tokens × 2 × params ÷ peak. That's where the FP4 tensor cores' 324 TFLOPS pay off, and why NVFP4 W4A4 (not just W4A16) matters for long prompts and RAG.
