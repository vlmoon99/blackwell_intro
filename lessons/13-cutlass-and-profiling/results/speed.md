### 3. Speed, power and clock (CUTLASS with swizzle=8)

| size   | kernel                          |   TFLOPS |   watts |   SM clock MHz |   % of measured peak |   % of peak at its own clock |   % of 500 dense (spec) |
|--------|---------------------------------|----------|---------|----------------|----------------------|------------------------------|-------------------------|
| 4096³  | cuBLAS NVFP4 (torch._scaled_mm) |    321.1 |    84.2 |         2187.9 |                 68.1 |                         74.7 |                    64.2 |
| 4096³  | ours NVFP4 (lesson 12 v3)       |    178.9 |    90.0 |         2339.8 |                 38.0 |                         38.9 |                    35.8 |
| 4096³  | CUTLASS NVFP4 (example 79a)     |    301.1 |         |                |                 63.9 |                              |                    60.2 |
| 4096³  | CUTLASS MXFP4 (example 79a)     |    313.1 |         |                |                 66.4 |                              |                    62.6 |
| 8192³  | cuBLAS NVFP4 (torch._scaled_mm) |    330.4 |    83.3 |         2151.0 |                 70.1 |                         78.2 |                    66.1 |
| 8192³  | ours NVFP4 (lesson 12 v3)       |    193.4 |    91.0 |         2292.2 |                 41.0 |                         42.9 |                    38.7 |
| 8192³  | CUTLASS NVFP4 (example 79a)     |    344.8 |         |                |                 73.2 |                              |                    69.0 |
| 8192³  | CUTLASS MXFP4 (example 79a)     |    354.8 |         |                |                 75.3 |                              |                    71.0 |
