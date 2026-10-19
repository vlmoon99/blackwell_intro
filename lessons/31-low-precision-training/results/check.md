### Lesson 31 building-block checks

| check                                                                 | value                    | note                                                                                  |
|-----------------------------------------------------------------------|--------------------------|---------------------------------------------------------------------------------------|
| fq_nvfp4 (round to nearest) vs common/formats.py                      | 100.0000% identical      | differences only at exact ties (common/formats rounds ties down, torch.round to even) |
| NVFP4 relative error (Gaussian-ish)                                   | 0.0952                   | ~9.5% as in lesson 15                                                                 |
| stochastic rounding: |mean of 2000 roundings - x| / |x|               | 0.0070                   | -> 0 as rounds grow (unbiased)                                                        |
| round to nearest: |rounded - x| / |x| (same values)                   | 0.1019                   | a fixed bias that never averages out                                                  |
| 2D tiles: fq(W)^T == fq(W^T)                                          | True                     | with 1D blocks the forward and backward weights differ:                               |
| 1D blocks: |fq(W)^T - fq(W^T)| / |W|                                  | 0.1302                   |                                                                                       |
| RHT: A·B^T unchanged                                                  | 3.15e-07                 | float32 rounding only                                                                 |
| A·B^T error in NVFP4, plain / with RHT: Gaussian                      | 0.1343 / 0.1347          |                                                                                       |
| A·B^T error in NVFP4, plain / with RHT: rare spikes x50 (1 in 256)    | 0.1156 / 0.1390          |                                                                                       |
| A·B^T error in NVFP4, plain / with RHT: heavy tail (Student-t, 3 dof) | 0.1309 / 0.1369          |                                                                                       |
| A·B^T error in NVFP4, plain / with RHT: per-token scale (log-normal)  | 0.1140 / 0.1368          |                                                                                       |
| fp8: rel. error y / dX / dW vs BF16                                   | 0.0369 / 0.0587 / 0.0590 |                                                                                       |
| nvfp4-fwd: rel. error y / dX / dW vs BF16                             | 0.1399 / 0.1020 / 0.0954 |                                                                                       |
| nvfp4-rtn: rel. error y / dX / dW vs BF16                             | 0.1399 / 0.1622 / 0.1345 |                                                                                       |
| nvfp4-sr: rel. error y / dX / dW vs BF16                              | 0.1399 / 0.1922 / 0.1670 |                                                                                       |
| nvfp4-sr-rht: rel. error y / dX / dW vs BF16                          | 0.1399 / 0.1923 / 0.1672 |                                                                                       |
| nvfp4-recipe: rel. error y / dX / dW vs BF16                          | 0.1459 / 0.1769 / 0.1670 |                                                                                       |
