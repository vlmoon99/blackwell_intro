### Tensor-core instructions in the compiled SASS (cuobjdump -sass)

| kernel          | tensor-core op               |   ldmatrix (LDSM) |   cp.async (LDGSTS) | example                                       |
|-----------------|------------------------------|-------------------|---------------------|-----------------------------------------------|
| 1_wmma_naive    | HMMA.16816.F32.BF16 ×10      |                 0 |                   0 | HMMA.16816.F32.BF16 R24, R8, R14, R24 ;       |
| 2_wmma_smem     | HMMA.16816.F32.BF16 ×16      |                 0 |                   0 | HMMA.16816.F32.BF16 R60, R76, R84, R60 ;      |
| 3_mma_ldmatrix  | HMMA.16816.F32.BF16 ×32      |                12 |                   2 | HMMA.16816.F32.BF16 R52, R80, R72, R52 ;      |
| 4_mma_pipelined | HMMA.16816.F32.BF16 ×32      |                12 |                   4 | HMMA.16816.F32.BF16 R60, R76, R72, R60 ;      |
| 5_mma_swizzled  | HMMA.16816.F32.BF16 ×32      |                12 |                   4 | HMMA.16816.F32.BF16 R52, R80, R72, R52 ;      |
| 6_mma_fp8       | QMMA.16832.F32.E4M3.E4M3 ×32 |                12 |                   4 | QMMA.16832.F32.E4M3.E4M3 R52, R80, R72, R52 ; |
