### (a1) Dot product of K standard-normal pairs: std grows like sqrt(K)

|     K |   std(a·b) |   sqrt(K) |   std(a·b / sqrt(K)) |
|-------|------------|-----------|----------------------|
|    16 |       4.01 |         4 |                1.003 |
|    64 |       8.06 |         8 |                1.007 |
|   256 |      16.01 |        16 |                1     |
|  1024 |      32.14 |        32 |                1.004 |
|  4096 |      64.15 |        64 |                1.002 |
| 16384 |     127.89 |       128 |                0.999 |

### (a2) Activation std through 50 random Linear+ReLU layers (width 1024)

| init                                |   layer 1 |   layer 10 |   layer 25 |   layer 50 |
|-------------------------------------|-----------|------------|------------|------------|
| std = 1 (naive)                     |    18.7   |   3.05e+13 | inf        | nan        |
| std = 1/sqrt(n) (Xavier/LeCun)      |     0.584 |   0.0271   |   0.000137 |   2.57e-08 |
| std = sqrt(2/n) (Kaiming, for ReLU) |     0.826 |   0.866    |   0.792    |   0.862    |

### (b) Softmax over a 32000-token vocab, averaged over 512 positions

| temperature   |   entropy (bits) |   2^H (effective choices) |   p(top-1) |   tokens kept by top-p 0.9 |   tokens kept by top-p 0.95 |
|---------------|------------------|---------------------------|------------|----------------------------|-----------------------------|
| 0 (greedy)    |             0    |                       1   |      1     |                          1 |                           1 |
| 0.3           |             0.37 |                       1.3 |      0.901 |                          1 |                           2 |
| 0.7           |             0.94 |                       1.9 |      0.76  |                          2 |                           2 |
| 1.0           |             2.35 |                       5.1 |      0.631 |                        187 |                         728 |
| 1.5           |            10.14 |                    1128.8 |      0.219 |                      11615 |                       16717 |
| 2.0           |            13.65 |                   12883.5 |      0.041 |                      18972 |                       23281 |

### (c) Start at 1.0, add 0.001 ten thousand times (exact answer 11.0), 4096 runs

| accumulator               |   mean result |   std over runs |
|---------------------------|---------------|-----------------|
| FP32 (reference)          |       11.0008 |          0      |
| BF16, round-to-nearest    |        1      |          0      |
| BF16, stochastic rounding |       10.9918 |          0.5811 |
