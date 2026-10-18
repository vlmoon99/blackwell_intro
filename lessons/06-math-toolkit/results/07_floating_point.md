### (a) Range vs precision of every format

| format   | bits       | max      | min normal   | eps (1 ULP at 1.0)   | decimal digits   | typical use                                        |
|----------|------------|----------|--------------|----------------------|------------------|----------------------------------------------------|
| FP32     | 32         | 3.4e+38  | 1.18e-38     | 1.19e-07             | 6.9              | master weights, optimizer state, accumulators      |
| TF32     | 19 (in 32) | 3.4e+38  | 1.18e-38     | 0.000977             | 3.0              | FP32 matmuls on tensor cores (input rounding only) |
| FP16     | 16         | 6.55e+04 | 6.1e-05      | 0.000977             | 3.0              | inference activations; training needs loss scaling |
| BF16     | 16         | 3.39e+38 | 1.18e-38     | 0.00781              | 2.1              | default for training + inference (FP32 range)      |
| FP8 E4M3 | 8          | 448      | 0.0156       | 0.125                | 0.9              | weights + activations (more precision)             |
| FP8 E5M2 | 8          | 5.73e+04 | 6.1e-05      | 0.25                 | 0.6              | gradients (more range)                             |
| FP6 E2M3 | 6          | 7.5      | 1            | 0.125                | 0.9              | MXFP6 weights/activations                          |
| FP6 E3M2 | 6          | 28       | 0.25         | 0.25                 | 0.6              | MXFP6, more range                                  |
| FP4 E2M1 | 4          | 6        | 1            | 0.5                  | 0.3              | NVFP4 / MXFP4 elements, only with block scales     |
| E8M0     | 8          | 1.7e+38  | 5.88e-39     | 1 (×2 steps)         | 0                | MX block scale: power of two only                  |

### (a2) Every value a tiny float can hold

| format   | non-negative values        | distinct finite values     |
|----------|----------------------------|----------------------------|
| FP4 E2M1 | 0, 0.5, 1, 1.5, 2, 3, 4, 6 | 15                         |
| FP8 E4M3 | 127 values, 0 … 448        | 253 (+2 NaN codes, no inf) |
| FP8 E5M2 | 0 … 57344                  | 247 (+2 inf, 6 NaN codes)  |

### (a3) Rounding and overflow

| test                                                | result         | exact        |
|-----------------------------------------------------|----------------|--------------|
| 1 + 2^-9 → BF16, round-to-nearest-even (mean of 1M) | 1.000000       | 1.001953     |
| 1 + 2^-9 → BF16, stochastic rounding (mean of 1M)   | 1.001958       | 1.001953     |
| 500 and 1e6 → FP8 E4M3 (PyTorch cast saturates)     | [448.0, 448.0] | max is 448   |
| 1e6 → FP8 E5M2 (cast)                               | [inf]          | max is 57344 |
| 1e6 → FP16 (cast)                                   | inf            | max is 65504 |

### (b) Summing many numbers: accumulator precision matters

| method (1M numbers in U(0,1), 1000 lanes × 1000 adds)   | sum        | relative error   |
|---------------------------------------------------------|------------|------------------|
| BF16 running sum, BF16 accumulator                      | 256,000.00 | 4.88e-01         |
| BF16 inputs, FP32 accumulator (tensor-core style)       | 499,789.01 | 1.09e-09         |
| FP32 running sum                                        | 499,790.62 | 2.74e-08         |
| FP32 running sum, Kahan compensated                     | 499,790.64 | 4.10e-10         |
| FP32 torch.sum (tree reduction)                         | 499,790.62 | 2.23e-08         |
| FP64 torch.sum (reference)                              | 499,790.64 | 0.00e+00         |

### (c) Softmax: overflow and the online trick

| case                                                     | result                   | note                                  |
|----------------------------------------------------------|--------------------------|---------------------------------------|
| FP16 naive exp(x)/Σexp(x), x = [10, 12, 15]              | [0.0, nan, nan]          | exp(12) = inf > 65504 → inf/inf = NaN |
| FP16 safe exp(x − max)/Σ                                 | [0.0064, 0.0471, 0.9463] | max |err| vs FP64 = 2.1e-04           |
| online softmax, 32 chunks of 1024 vs full softmax (FP32) |                          | max |diff| = 1.5e-08                  |

### (d) Order changes the answer

| expression                          | FP32 result   |
|-------------------------------------|---------------|
| (1e8 + −1e8) + 1                    | 1             |
| 1e8 + (−1e8 + 1)                    | 0             |
| 10M randn: torch.sum                | 3912.350586   |
| 10M randn: sum of 1000 chunks       | 3912.350830   |
| 10M randn: sum of reversed          | 3912.350586   |
| 10M randn: sum after random shuffle | 3912.351074   |
| 10M randn: FP64 reference           | 3912.351096   |
