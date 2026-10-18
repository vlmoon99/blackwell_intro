### (a) One 4096³ BF16 matmul timed 200 times individually (CUDA events)

| samples                     |   n |   mean ms |   median ms |   p1 ms |   p99 ms |   max ms |   std ms | 95% CI of mean   |   TFLOPS @ median |
|-----------------------------|-----|-----------|-------------|---------|----------|----------|----------|------------------|-------------------|
| all 200 (incl. first calls) | 200 |     2.438 |       1.529 |   1.475 |    1.98  |  176.852 |   12.395 | ±1.718           |              89.9 |
| after dropping first 10     | 190 |     1.564 |       1.53  |   1.479 |    1.972 |    1.996 |    0.105 | ±0.015           |              89.8 |

First 5 calls (ms): 176.85, 1.53, 1.46, 1.50, 1.54

### (b) 95% confidence interval of an eval score, true accuracy 70%

|   questions n |   formula ±(points) |   bootstrap ±(points) | fresh re-runs: 95% range   |
|---------------|---------------------|-----------------------|----------------------------|
|            50 |                12.7 |                  12   | 58.0 – 82.0                |
|           100 |                 9   |                   8   | 61.0 – 79.0                |
|           500 |                 4   |                   3.9 | 66.0 – 74.0                |
|          1000 |                 2.8 |                   2.8 | 67.1 – 72.7                |
|          5000 |                 1.3 |                   1.3 | 68.7 – 71.3                |

### (b2) Model A vs model B on the same 500 questions

| test                                       |   difference (points) |   95% CI ±(points) | significant?   |
|--------------------------------------------|-----------------------|--------------------|----------------|
| unpaired (treat runs as independent)       |                     4 |                5.6 | no             |
| paired (same questions, per-question diff) |                     4 |                2.5 | yes            |

### (c) Same NVFP4 quantizer (common/formats.py), three tensors with std 1

| tensor 4096×4096                |   skew |   kurtosis |    MSE |   RMSE / RMS(x) |   SNR dB |   cosine |   max abs err |   median rel. err |   SNR dB, INT4 per-tensor |
|---------------------------------|--------|------------|--------|-----------------|----------|----------|---------------|-------------------|---------------------------|
| normal                          |    0   |        3   | 0.009  |           0.095 |     20.4 |   0.9955 |         0.742 |             0.102 |                      13.3 |
| Student-t (ν=3)                 |   -0.8 |      444.6 | 0.0082 |           0.091 |     20.9 |   0.9959 |         4.347 |             0.119 |                       0.2 |
| normal + 1% outlier columns ×20 |    0.1 |      195.6 | 0.0082 |           0.091 |     20.9 |   0.9959 |         3.974 |             0.112 |                       6.2 |

Kurtosis of a normal = 3. All columns except the last are NVFP4 (one scale per 16 values); the last column is plain INT4 with one scale per tensor.
