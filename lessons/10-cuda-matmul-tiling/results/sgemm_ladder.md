### FP32 SGEMM ladder, 4096^3, NVIDIA GB10

| step                 | what changed                                                        |    ms |   GFLOPS |   % of cuBLAS | FLOP/B requested (computed)   | smem loads per FMA (computed)   | max rel err vs cuBLAS   |
|----------------------|---------------------------------------------------------------------|-------|----------|---------------|-------------------------------|---------------------------------|-------------------------|
| 1_naive              | one thread per output; a warp reads 32 different rows (uncoalesced) | 619.8 |      222 |           1.2 | 0.25                          | -                               | 0.00e+00                |
| 2_coalesced          | a warp reads 32 neighbouring columns: one wide transaction          | 123.9 |     1109 |           6.2 | 0.25                          | -                               | 0.00e+00                |
| 3_smem_tiling        | 32x32 tiles in shared memory, each value reused 32x                 |  73.4 |     1872 |          10.4 | 8                             | 2                               | 0.00e+00                |
| 4_blocktile_1d       | each thread computes 8 outputs; a B value is reused from a register |  22.3 |     6163 |          34.3 | 16                            | 1.125                           | 0.00e+00                |
| 5_blocktile_2d       | each thread computes an 8x8 block: an outer product per k step      |  13.6 |    10088 |          56.2 | 32                            | 0.25                            | 0.00e+00                |
| 6_vectorized         | 128-bit float4 loads/stores, A tile transposed in shared memory     |   9.7 |    14217 |          79.2 | 32                            | 0.25 (as float4)                | 0.00e+00                |
| cuBLAS (in sgemm.cu) | NVIDIA's tuned kernel                                               |   7.7 |    17944 |         100.0 | -                             | -                               | 0                       |
| torch a @ b (FP32)   | same cuBLAS, called from PyTorch                                    |   7.7 |    17891 |          99.7 | -                             | -                               | -                       |
