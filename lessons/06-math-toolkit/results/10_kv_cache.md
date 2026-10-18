### (c) KV cache (computed, 1 Spark, ~115 GB usable assumed)

| model         | KV bytes/token   | KV per 1k tokens   | KV per 32k sequence   | free after NVFP4 weights   |   max 32k seqs (BF16 KV) |   max 32k seqs (FP8 KV) |
|---------------|------------------|--------------------|-----------------------|----------------------------|--------------------------|-------------------------|
| Qwen3-8B      | 144 KiB          | 0.147 GB           | 4.83 GB               | 110 GB                     |                       22 |                      45 |
| Qwen3-30B-A3B | 96 KiB           | 0.098 GB           | 3.22 GB               | 98 GB                      |                       30 |                      60 |
| Llama-3-70B   | 320 KiB          | 0.328 GB           | 10.74 GB              | 75 GB                      |                        7 |                      14 |
