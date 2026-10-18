### 3. Speed: our kernel vs cuBLAS

| size   | kernel                                                   |   TFLOPS |
|--------|----------------------------------------------------------|----------|
| 4096³  | cuBLAS NVFP4 (torch._scaled_mm)                          |    325.3 |
| 4096³  | ours NVFP4 v1 plain loads (2 stages)                     |    180.7 |
| 4096³  | ours NVFP4 v2 + ldmatrix (4 stages)                      |    194.7 |
| 4096³  | ours NVFP4 v3 + block swizzle (4 stages)                 |    185.8 |
| 4096³  | ours MXFP4 v3 + block swizzle (3 stages)                 |    196.3 |
| 4096³  | cuBLAS MXFP4: refused ('Invalid scaling configuration.') |    nan   |
| 8192³  | cuBLAS NVFP4 (torch._scaled_mm)                          |    347.6 |
| 8192³  | ours NVFP4 v1 plain loads (2 stages)                     |     87.7 |
| 8192³  | ours NVFP4 v2 + ldmatrix (2 stages)                      |    103.2 |
| 8192³  | ours NVFP4 v3 + block swizzle (3 stages)                 |    201.9 |
| 8192³  | ours MXFP4 v3 + block swizzle (3 stages)                 |    211.7 |
| 8192³  | cuBLAS MXFP4: refused ('Invalid scaling configuration.') |    nan   |
