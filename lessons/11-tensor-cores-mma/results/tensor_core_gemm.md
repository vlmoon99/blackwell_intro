### BF16 / FP8 GEMM on tensor cores, NVIDIA GB10

| kernel                          | what                                                   |   TFLOPS 4096³ |   % of cuBLAS BF16 4096³ | TFLOPS 8192³   | % of cuBLAS BF16 8192³   | max rel err vs cuBLAS   |
|---------------------------------|--------------------------------------------------------|----------------|--------------------------|----------------|--------------------------|-------------------------|
| 1_wmma_naive                    | WMMA 16x16x16, fragments loaded from global memory     |            5.4 |                      7.4 | skipped        | -                        | 0.00e+00                |
| 2_wmma_smem                     | WMMA + 128x128 shared-memory tiles                     |           39.0 |                     53.1 | 29.48          | 31.5                     | 0.00e+00                |
| 3_mma_ldmatrix                  | PTX mma.sync m16n8k16 + ldmatrix, cp.async, no overlap |           40.1 |                     54.7 | 29.8           | 31.8                     | 0.00e+00                |
| 4_mma_pipelined                 | same + 2-stage cp.async pipeline (double buffering)    |           44.9 |                     61.2 | 29.69          | 31.7                     | 0.00e+00                |
| 5_mma_swizzled                  | same + grouped block order for L2 reuse                |           62.8 |                     85.6 | 65.84          | 70.3                     | 0.00e+00                |
| 6_mma_fp8                       | same kernel, FP8 E4M3 inputs (mma.sync m16n8k32)       |          118.5 |                    161.7 | 131.89         | 140.9                    | 6.77e-08                |
| cuBLAS_bf16                     | cuBLAS BF16 (cublasGemmEx)                             |           73.3 |                    100.0 | 93.62          | 100.0                    | 0                       |
| torch BF16 a @ b.T              | PyTorch reference                                      |           95.9 |                    130.8 | 95.6           | 102.1                    | -                       |
| torch._scaled_mm FP8 (cuBLASLt) | PyTorch reference                                      |          180.2 |                    245.7 | 196.1          | 209.5                    | -                       |
