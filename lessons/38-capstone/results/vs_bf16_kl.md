### How far each 4-bit checkpoint drifts from the original BF16 weights (KL(BF16 || NVFP4), top 20 tokens)

| compared with BF16                                                     |   positions |   KL mean |   KL p99 | top-1 agree   |
|------------------------------------------------------------------------|-------------|-----------|----------|---------------|
| Qwen3.6-35B-A3B NVFP4 (NVIDIA), 1 Spark                                |       16368 |   0.04075 |  0.41504 | 90.26%        |
| Qwen3.6-35B-A3B NVFP4 (ours), 1 Spark                                  |       16368 |   0.02549 |  0.30238 | 93.08%        |
| Qwen3.6-35B-A3B NVFP4 + FP8 attention (extra), 1 Spark                 |       16368 |   0.03045 |  0.36597 | 92.24%        |
| Qwen3.6-35B-A3B NVFP4 + FP8 attention + NVFP4 lm_head (extra), 1 Spark |       16368 |   0.04049 |  0.39653 | 90.59%        |
| Qwen3.6-35B-A3B NVFP4 + FP8 attention + FP8 lm_head (extra), 1 Spark   |       16368 |   0.03228 |  0.37033 | 91.90%        |
