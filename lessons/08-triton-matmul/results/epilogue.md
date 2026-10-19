### Fused bias + SiLU epilogue, N=12288 K=4096, TFLOPS (incl. epilogue)

|    M |   torch: silu(x@w + bias), 3 kernels |   torch: silu(addmm), 2 kernels |   Triton fused epilogue, 1 kernel |
|------|--------------------------------------|---------------------------------|-----------------------------------|
|  128 |                                 27.0 |                            28.2 |                              30.0 |
| 4096 |                                 64.2 |                            76.3 |                             104.7 |
