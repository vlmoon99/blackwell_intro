# 36 · Tensor and pipeline parallel inference: when do two Sparks beat one?

**Goal:** serve one model across both Sparks, the two standard ways, and find out when it's worth it. Predict it first from lesson 35's link numbers and lesson 16's "decode is reading", then measure with vLLM on Qwen3-8B (fits on one Spark easily) and on the course's MoE target, Qwen3.6-35B-A3B in NVIDIA's NVFP4 (22 GB).

```bash
bash lessons/36-parallel-inference/serve2.sh                  # 6 configs, ~40 min, both GPUs idle
bash lessons/36-parallel-inference/serve2.sh 8b-tp2           # one config
```

[serve2.sh](serve2.sh) uses vLLM's own multi-node launcher (no Ray): the same `vllm serve` command on both Sparks, with `--nnodes 2 --node-rank 0|1 --master-addr <Spark-1 link IP>`. Spark-2 runs `--headless` (workers only); Spark-1 serves the API. NCCL talks over both RDMA rails (lesson 35). Every config is benchmarked with lesson 25's client: a ~589-token prompt, 256 new tokens, at 1, 8 and 32 concurrent users.

## 1. Two ways to split a model

| | Tensor parallel (TP=2) | Pipeline parallel (PP=2) |
|---|---|---|
| What each GPU holds | half of **every** weight matrix (column/row split) | the first or the second half of the **layers** |
| Weights read per token per GPU | half | half |
| Communication | **2 all-reduces per layer** (after attention, after the MLP), each `hidden × users × 2` bytes | **1 send** per token between the stages, `hidden × users × 2` bytes |
| One user | both GPUs work on the same token at once → up to 2× faster, minus the all-reduces | stage 2 waits for stage 1 → **no faster** (one GPU always idle) |
| Many users | same | the stages work on different batches at once → up to 2× throughput |

The napkin numbers, using lesson 35's measured NCCL times ([report.py](report.py)):
- Qwen3-8B: 36 layers × 2 = **72 all-reduces per token**. One user's message is 4,096 × 2 = 8 KiB, which lesson 35 measured at ~25 µs per all-reduce. So TP=2 adds 72 × 25 µs ≈ 1.8 ms to a step that takes ~72 ms on one Spark, and halves the rest: predicted **~38 ms** per token, 1.9× faster.
- The MoE has 40 layers and a smaller hidden size (2,048), but only ~3 B of its 35 B parameters are active per token, so a decode step is already short on one Spark: the fixed all-reduce cost is a much larger share of it.

## 2. Measured

Tables: [serving.md](results/serving.md), [napkin_vs_measured.md](results/napkin_vs_measured.md); raw: `results/raw/`.

![serving](results/serving.png)

| Model | Setup | ITL, 1 user | tok/s, 1 user | tok/s, 8 users | tok/s, 32 users |
|---|---|---|---|---|---|
| Qwen3-8B BF16 | 1 Spark | 72.7 ms | 13.7 | 113 | 409 |
| | **2 Sparks, TP=2** | **45.3 ms** | **22.0 (1.6×)** | **195 (1.7×)** | **657 (1.6×)** |
| | 2 Sparks, PP=2 | 74.4 ms | 13.4 | 104 | 382 |
| Qwen3.6-35B-A3B NVFP4 | 1 Spark | 12.8 ms | 77.8 | 272 | 493 |
| | **2 Sparks, TP=2** | **9.1 ms** | **109 (1.4×)** | **388 (1.4×)** | **755 (1.5×)** |
| | 2 Sparks, PP=2 | 13.1 ms | 75.3 | 286 | 491 |

Napkin vs measured decode step (ITL):

| Model | Users | 1 Spark | TP=2 napkin | TP=2 measured | PP=2 napkin | PP=2 measured |
|---|---|---|---|---|---|---|
| Qwen3-8B | 1 | 72.7 ms | 38.2 ms | 45.3 ms | 72.7 ms | 74.4 ms |
| | 8 | 69.9 ms | 37.4 ms | 39.3 ms | 69.9 ms | 75.3 ms |
| | 32 | 77.3 ms | 48.1 ms | 48.0 ms | 77.4 ms | 82.7 ms |
| Qwen3.6-35B-A3B | 1 | 12.8 ms | 7.9 ms | 9.1 ms | 12.9 ms | 13.1 ms |
| | 8 | 26.9 ms | 15.6 ms | 17.2 ms | 26.9 ms | 24.2 ms |
| | 32 | 54.1 ms | 30.4 ms | 33.7 ms | 54.1 ms | 52.7 ms |

### What you're seeing

1. **Tensor parallel makes the 8B 1.6× faster for one user, and 1.6-1.7× for many.** The napkin (half the bytes per GPU + 72 all-reduces at lesson 35's latency) predicts 38 ms per token; measured 45 ms at one user and 39-48 ms at 8-32 users, within 5% where the batch is larger. The ~7 ms extra at batch 1 is likely per-step overhead the napkin ignores: two machines must also agree on every scheduling step, and two GPUs' CUDA graphs launch in lockstep.
2. **Pipeline parallel gives nothing here, as predicted for one user** (74 vs 73 ms): a token still passes all 36 layers, now on two GPUs one after the other. The napkin's hope for *many* users (both stages busy with different batches) didn't show: 382 vs 409 tok/s at 32 users. vLLM keeps only as many batches in flight as it schedules, and with one engine step at a time stage 2 mostly waits for stage 1. PP is for models that don't fit on one GPU, not for speed.
3. **Two Sparks beat one when the work is big per token.** For the 8B, a token is 72 ms of reading weights, and halving that pays for 72 small all-reduces many times over. For the MoE, a token is only 12.8 ms on one Spark (3 B active parameters in 4 bits), and the napkin says TP=2 can at best take it to ~8 ms: 80 all-reduces of ~18 µs each are a fixed 1.4 ms, and the rest doesn't shrink perfectly. Measured: 9.1 ms, so **1.4× for one user** (109 vs 78 tok/s), and 1.5× at 32 users (755 vs 493 tok/s); lesson 38's 500-question run got the same 1.5× (674 vs 444 tok/s). The 8B gains about the same ratio, but from a much slower start: for one user the MoE on one Spark (78 tok/s) is already 3.5× faster than the 8B on two (22 tok/s). PP=2 again changes nothing (13.1 vs 12.8 ms; 491 vs 493 tok/s at 32 users).
4. **Multi-node startup was fragile, until we found a boot setting.** Two-Spark starts failed with `ibv_reg_mr_iova2 failed with error Cannot allocate memory` (NCCL registering memory with the NIC, always on Spark-1), even with `NCCL_DMABUF_ENABLE=0` and pauses between runs (lesson 35). Across this lesson and lesson 38: 8B TP=2 and PP=2 started on the first try in the last pass and failed in the two before; the MoE with TP=2 started 2 times in 8; with PP=2 it came up twice and then failed every request with the same error. The cause turned out to be one kernel boot parameter missing on Spark-1 (`kho=off`, lesson 35, "When NCCL can't register memory"). After installing it and rebooting, MoE TP=2 and PP=2 both started on the first attempt and served every request. [serve2.sh](serve2.sh) still retries up to 3 times and probes with a real completion before trusting a "ready" server: cheap insurance for any multi-node job.

## Go deeper

- **Expert parallel:** for an MoE, vLLM can also put different experts on different GPUs (`--enable-expert-parallel`): tokens travel to their experts (all-to-all) instead of all-reducing activations.
- **When the model doesn't fit:** everything above assumes one Spark could hold the model. A model that needs 2 × 128 GB has no 1-Spark baseline; then PP is often the better first choice (less traffic per token), and TP is what you add for speed.
- **Disaggregated serving:** prefill (compute-bound) on one Spark and decode (bandwidth-bound) on the other, shipping the KV cache over the link. At ~144 KiB per token (Qwen3-8B, lesson 23), a 4k-token prompt's cache is 0.6 GB: ~25 ms on both rails.
