# 16 · Fewer bytes, faster tokens

**Goal:** see with a stopwatch why quantization makes chat faster. Time one decode step of Qwen3-8B's linear layers (36 blocks × q, k, v, o, gate, up, down = 252 matmuls) with the weights in BF16, FP8 and NVFP4, at 1 to 64 users, and compare with the simplest possible model: **time = weight bytes ÷ memory bandwidth**.

```bash
uv run -q lessons/16-fewer-bytes-faster-tokens/decode_sim.py     # ~1 min, needs ~20 GB free
```

The weights are random (speed doesn't depend on the values), so no model download is needed. Each step is captured in a **CUDA graph**, like vLLM does, so we time the GPU and not Python.

## 1. Decoding is reading

To produce one token, every weight of the model is read once from memory, then multiplied by a single row of activations (→ 06.10). That's a matrix-vector product: 2 FLOPs per weight, and 2 bytes per weight in BF16. GB10 can do ~100 BF16 TFLOPS but only reads ~245 GB/s (lesson 02), so the maths unit waits for memory almost all the time. Lesson 02's roofline in one sentence: **at batch 1 the speed is set by bytes, not FLOPs.**

So the prediction is simple. Qwen3-8B's linear weights are 6.9 B parameters:

| Format | Bytes per weight | Weights | Bound: bytes ÷ 245 GB/s |
|---|---|---|---|
| BF16 | 2 | 13.9 GB | 56.8 ms |
| FP8 | 1 (+ one scale per tensor) | 6.9 GB | 28.4 ms |
| NVFP4 | 0.5 + 1/16 (FP8 scale per 16 values) | 3.9 GB | 16.0 ms |

## 2. Measured

![decode step](results/decode_step.png)

One decode step, linear layers only (attention and the KV cache come on top; lesson 25 adds them). Full table: [decode_step.md](results/decode_step.md).

| Format | Batch 1 ms | Batch 1 tok/s | % of bound | Batch 64 ms | Batch 64 tok/s (all users) | Speed-up vs BF16 |
|---|---|---|---|---|---|---|
| BF16 | 71.9 | 13.9 | 79% | 65.7 | 974 | 1.0× |
| FP8 | 40.2 | 24.9 | 71% | 31.3 | 2,045 | 1.8-2.1× |
| NVFP4 | 18.3 | 54.6 | 87% | 19.7 | 3,241 | **3.2-3.9×** |
| W4A16 naive (decode to BF16, then matmul) | 3,388 | 0.3 | 0.5% | | | 0.02× |
| W4A16 fused (Triton GEMV, decode in registers) | **16.7** | **59.9** | **96%** | | | **4.3×** |

Setup facts ([setup.md](results/setup.md)): measured read bandwidth 245 GB/s; `torch._scaled_mm` accepts M = 1 for both FP8 and NVFP4 on GB10; the fused kernel matches dequantize + matmul to 1.7e-3 (BF16 rounding); the NVFP4 batch-1 step without a CUDA graph takes 19.0 ms instead of 18.3.

### What you're seeing

1. **Time follows bytes.** Half the bytes (FP8) is ~2× faster, a quarter of the bytes plus scales (NVFP4) is 3.2-3.9× faster. Every format lands at 70-97% of the bytes ÷ bandwidth line. That's the whole speed case for quantization in one table.
2. **Batch is almost free.** Going from 1 user to 64 costs at most 8% more time per step (BF16 and FP8 even get faster, see point 3), because the weights are read once and used for all 64 rows. Total throughput rises ~60× (BF16 974 tok/s, NVFP4 3,241 tok/s). This is why serving engines batch everything, and why the KV cache (which is *per user* and can't be shared) becomes the limit later (lesson 14, section 4).
3. **Batch 1 is slightly worse than batch 4** for BF16 and FP8 (79% vs 97% of the bound). With a single row, cuBLAS picks GEMV-style kernels that don't keep enough bytes in flight. NVFP4 doesn't show it because its kernel is already near the limit.
4. **How you dequantize matters more than the format.** The same 4-bit weights are **200× slower** if you first expand them to a BF16 matrix in memory (naive): you write and re-read 14 GB per token instead of reading 3.9 GB. The fused kernel reads the 4-bit bytes and decodes them in registers, and hits 96% of the bound, the best of all rows. This is exactly what Marlin and Machete do in vLLM for W4A16 checkpoints (lesson 18).
5. **W4A16 fused beats NVFP4 W4A4 at batch 1** (16.7 vs 18.3 ms). At batch 1 the activations don't matter: both read the same weight bytes, and the GEMV doesn't need to quantize the activation row first. W4A4 wins once the batch is large enough that the maths matters (prefill, many users), because then the FP4 tensor cores do 4× the work of BF16.
6. **CUDA graphs save ~0.7 ms here**: 252 kernel launches × ~3 µs. Small for an 8B model, but it grows with layer count and matters more on small models, where a step is only a few ms.

## Go deeper

- **The real model:** attention, norms and the KV cache add bytes per step; lesson 25 times a whole decode step. For long contexts the KV cache can outweigh the weights, and then KV-cache quantization (FP8 KV) is the next lever.
- **Why not INT4 tensor cores?** The fast 4-bit path on GB10 is FP4 (E2M1) with block scales (lessons 12-13). INT4 weights (GPTQ, AWQ) are decoded to BF16 in registers, as in our fused kernel.
- **Try it:** change `BATCHES` to `[1, 128, 256, 512]` and watch where NVFP4's time starts to rise: that's the point where the step stops being memory-bound and the FP4 tensor cores start to matter.
