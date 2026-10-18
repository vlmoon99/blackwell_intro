### vLLM sanity check (greedy, thinking off) and single-stream decode speed

| checkpoint | decode tok/s (1 stream) | answer 1 | answer 2 | answer 3 |
|---|---|---|---|---|
| BF16 (original) | 14.7 | Canberra | 391 | A GPU tensor core accelerates matrix operations, particularl |
| W4A16 INT4 g128, round-to-nearest | 44.4 | Canberra | 391 | A GPU tensor core accelerates matrix operations essential fo |
| W4A16 INT4 g128, GPTQ | 44.2 | Canberra. | 391 | A GPU tensor core performs specialized matrix operations to  |
| NVFP4 weights, BF16 activations | 41.5 | Canberra | 391 | A GPU tensor core accelerates matrix operations essential fo |
| NVFP4 weights + activations (W4A4) | 40.2 | Canberra | 391 | A GPU tensor core accelerates matrix operations, particularl |
| FP8 weights (per channel) + dynamic FP8 activations (per token) | 25.9 | Canberra | 391 | A GPU tensor core accelerates matrix operations, particularl |
