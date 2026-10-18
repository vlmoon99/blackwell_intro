### BF16 / FP8 GEMM on tensor cores, NVIDIA GB10

| kernel                          | what                                                   |   TFLOPS 4096³ |   % of cuBLAS BF16 4096³ | TFLOPS 8192³   | % of cuBLAS BF16 8192³   | max rel err vs cuBLAS   |
|---------------------------------|--------------------------------------------------------|----------------|--------------------------|----------------|--------------------------|-------------------------|
| 1_wmma_naive                    | WMMA 16x16x16, fragments loaded from global memory     |            5.5 |                      7.4 | skipped        | -                        | 0.00e+00                |
| 2_wmma_smem                     | WMMA + 128x128 shared-memory tiles                     |           38.9 |                     52.5 | 29.0           | 31.6                     | 0.00e+00                |
| 3_mma_ldmatrix                  | PTX mma.sync m16n8k16 + ldmatrix, cp.async, no overlap |           40.7 |                     54.9 | 29.73          | 32.4                     | 0.00e+00                |
| 4_mma_pipelined                 | same + 2-stage cp.async pipeline (double buffering)    |           45.5 |                     61.4 | 28.68          | 31.3                     | 0.00e+00                |
| 5_mma_swizzled                  | same + grouped block order for L2 reuse                |           62.8 |                     84.7 | 64.71          | 70.5                     | 0.00e+00                |
| 6_mma_fp8                       | same kernel, FP8 E4M3 inputs (mma.sync m16n8k32)       |          118.7 |                    160.1 | 129.7          | 141.3                    | 6.77e-08                |
| cuBLAS_bf16                     | cuBLAS BF16 (cublasGemmEx)                             |           74.2 |                    100.0 | 91.77          | 100.0                    | 0                       |
| torch BF16 a @ b.T              | PyTorch reference                                      |           95.0 |                    128.2 | 93.2           | 101.5                    | -                       |
| torch._scaled_mm FP8 (cuBLASLt) | PyTorch reference                                      |          180.7 |                    243.7 | 190.4          | 207.5                    | -                       |
