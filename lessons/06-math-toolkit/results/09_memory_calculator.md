### (c) Memory for weights + grads + optimizer only (no activations, no KV cache); ✅ = fits in ~115 GB

| model             |   params (B) | LoRA params (M)   | full FT, AdamW (16 B/p)   | full FT, 8-bit Adam (10 B/p)   | LoRA r=16, BF16 base   | QLoRA r=16, 4-bit base   | inference BF16   | inference NVFP4   |
|-------------------|--------------|-------------------|---------------------------|--------------------------------|------------------------|--------------------------|------------------|-------------------|
| 0.6B (Qwen3-0.6B) |          0.6 | 10 (1.69%)        | 9.5 GB ✅                  | 6.0 GB ✅                       | 1.4 GB ✅               | 0.5 GB ✅                 | 1.2 GB ✅         | 0.3 GB ✅          |
| 8B (Qwen3-8B)     |          8.2 | 44 (0.53%)        | 131 GB ❌                  | 82 GB ✅                        | 17 GB ✅                | 5.3 GB ✅                 | 16 GB ✅          | 4.6 GB ✅          |
| 14B (Qwen3-14B)   |         14.8 | 64 (0.43%)        | 236 GB ❌                  | 148 GB ❌                       | 31 GB ✅                | 9.3 GB ✅                 | 30 GB ✅          | 8.3 GB ✅          |
| 32B (Qwen3-32B)   |         32.8 | 134 (0.41%)       | 524 GB ❌                  | 328 GB ❌                       | 68 GB ✅                | 21 GB ✅                  | 66 GB ✅          | 18 GB ✅           |
| 70B (Llama-3-70B) |         70.5 | 207 (0.29%)       | 1129 GB ❌                 | 706 GB ❌                       | 144 GB ❌               | 43 GB ✅                  | 141 GB ❌         | 40 GB ✅           |
