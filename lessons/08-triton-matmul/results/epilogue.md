### Fused bias + SiLU epilogue, N=12288 K=4096, TFLOPS (incl. epilogue)

|    M |   torch: silu(x@w + bias), 3 kernels |   torch: silu(addmm), 2 kernels |   Triton fused epilogue, 1 kernel |
|------|--------------------------------------|---------------------------------|-----------------------------------|
|  128 |                                 26.8 |                            28.1 |                              29.8 |
| 4096 |                                 64.6 |                            75.3 |                             104.9 |
