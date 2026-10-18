### 1. CUTLASS correctness (its own CPU reference)

| kernel        | check                        | result   |
|---------------|------------------------------|----------|
| CUTLASS NVFP4 | vs CPU reference GEMM, 1024³ | Passed   |
| CUTLASS MXFP4 | vs CPU reference GEMM, 1024³ | Passed   |
