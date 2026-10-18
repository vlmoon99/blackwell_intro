### 2. Our NVFP4 bytes on the FP4 tensor cores (L18.q_proj x random activations)

| check                                          | result   |
|------------------------------------------------|----------|
| tensor cores vs our dequant+matmul (rel. diff) | 4.48e-07 |
| tensor cores vs exact FP32 (rel. error)        | 13.45%   |
