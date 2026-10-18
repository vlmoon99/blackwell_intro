### Prefill, one attention layer of Qwen3-8B (causal, batch 1)

| method               |   prompt tokens |    ms |   TFLOPS |   prompt tokens/s (one layer) |
|----------------------|-----------------|-------|----------|-------------------------------|
| naive (PyTorch)      |             512 |   2.2 |      1.0 |                      229575.2 |
| SDPA (PyTorch)       |             512 |   0.1 |     41.9 |                     9990009.7 |
| flash_prefill (ours) |             512 |   0.1 |     34.9 |                     8323817.5 |
| naive (PyTorch)      |            1024 |   8.4 |      1.0 |                      121776.7 |
| SDPA (PyTorch)       |            1024 |   0.2 |     56.1 |                     6691725.9 |
| flash_prefill (ours) |            1024 |   0.2 |     43.7 |                     5212214.5 |
| naive (PyTorch)      |            2048 |  32.7 |      1.0 |                       62568.7 |
| SDPA (PyTorch)       |            2048 |   0.5 |     69.0 |                     4113927.5 |
| flash_prefill (ours) |            2048 |   0.7 |     48.7 |                     2900403.0 |
| naive (PyTorch)      |            4096 | 130.1 |      1.1 |                       31480.2 |
| SDPA (PyTorch)       |            4096 |   1.7 |     79.2 |                     2361068.3 |
| flash_prefill (ours) |            4096 |   2.5 |     54.5 |                     1625284.7 |
| SDPA (PyTorch)       |            8192 |   6.6 |     83.5 |                     1243667.1 |
| flash_prefill (ours) |            8192 |   9.7 |     56.5 |                      841536.1 |
