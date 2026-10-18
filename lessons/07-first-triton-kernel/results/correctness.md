### Correctness vs PyTorch

| kernel                         | max rel error   |
|--------------------------------|-----------------|
| vector add (FP32, n=1,000,003) | 0.0e+00 ok      |
| SiLU(x)*y (BF16)               | 2.4e-03 ok      |
| softmax 1000x3000 (FP32)       | 8.6e-08 ok      |
| softmax of 1e4 (overflow test) | 0.0e+00 ok      |
