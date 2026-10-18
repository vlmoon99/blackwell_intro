### (a) Rounding noise: measured MSE vs Δ²/12 (per-tensor absmax)

| data            | bits   | step Δ   | predicted MSE Δ²/12   | measured MSE   | measured/predicted   | SNR dB   |
|-----------------|--------|----------|-----------------------|----------------|----------------------|----------|
| uniform U(−1,1) | 8      | 0.0079   | 5.167e-06             | 5.165e-06      | 1.00                 | 48.1     |
| uniform U(−1,1) | 4      | 0.1429   | 1.701e-03             | 1.701e-03      | 1.00                 | 22.9     |
| normal N(0,1)   | 8      | 0.0419   | 1.460e-04             | 1.459e-04      | 1.00                 | 38.4     |
| normal N(0,1)   | 4      | 0.7594   | 4.806e-02             | 4.805e-02      | 1.00                 | 13.2     |

### (b) INT4 on heavy-tailed weights (Student-t, ν=4, 4096×4096): smaller groups, less error

| INT4 granularity (FP16 scale)   | bits / weight   | relative error   |
|---------------------------------|-----------------|------------------|
| per-tensor                      | 4.000           | 0.9669           |
| per-channel (4096)              | 4.004           | 0.4340           |
| group 128                       | 4.125           | 0.1928           |
| group 64                        | 4.250           | 0.1601           |
| group 32                        | 4.500           | 0.1314           |
| group 16                        | 5.000           | 0.1058           |

### (c) Clipping: INT4 per-channel, MSE relative to plain absmax (lower is better)

| data         | clip ratio   | MSE vs no clipping   |
|--------------|--------------|----------------------|
| normal       | 1.0          | 1.000                |
| normal       | 0.9          | 0.812                |
| normal       | 0.8          | 0.654                |
| normal       | 0.7          | 0.551                |
| normal       | 0.6          | 0.573                |
| normal       | 0.5          | 0.903                |
| normal       | 0.4          | 1.955                |
| normal       | 0.3          | 4.566                |
| heavy-tailed | 1.0          | 1.000                |
| heavy-tailed | 0.9          | 0.843                |
| heavy-tailed | 0.8          | 0.697                |
| heavy-tailed | 0.7          | 0.565                |
| heavy-tailed | 0.6          | 0.454                |
| heavy-tailed | 0.5          | 0.372                |
| heavy-tailed | 0.4          | 0.334                |
| heavy-tailed | 0.3          | 0.378                |

### (d) Relative error: integer vs float 4-bit grids

| data                  | INT4 g16 + FP8 scale (4.5 b)   | NVFP4 (4.5 b)   | MXFP4 (4.25 b)   | INT4 per-channel (4 b)   |
|-----------------------|--------------------------------|-----------------|------------------|--------------------------|
| uniform               | 0.0662                         | 0.1016          | 0.1441           | 0.0714                   |
| normal                | 0.0863                         | 0.0951          | 0.1150           | 0.1570                   |
| heavy-tailed (t, ν=4) | 0.1072                         | 0.0918          | 0.1314           | 0.4340                   |

### (e) GPTQ-lite vs round-to-nearest on a 512×512 layer (held-out inputs)

| bits (group 128)   | weight error RTN   | weight error GPTQ   | output error RTN ‖WX−ŴX‖/‖WX‖   | output error GPTQ   | output error GPTQ act-order   | best gain vs RTN   |
|--------------------|--------------------|---------------------|---------------------------------|---------------------|-------------------------------|--------------------|
| 4                  | 0.1175             | 0.2213              | 0.1164                          | 0.0955              | 0.0811                        | 1.44×              |
| 3                  | 0.2745             | 0.5422              | 0.2737                          | 0.2381              | 0.1976                        | 1.39×              |
