### Build-up at 2048^3 BF16

| step                                  | tile AI (FLOP/byte)   |   TFLOPS | max rel err   |
|---------------------------------------|-----------------------|----------|---------------|
| 1 naive: 1 output/program, CUDA cores | ~0.5                  |      0.1 | 3.9e-03 ok    |
| 2 register tile 32x32, CUDA cores     | 16                    |      2.9 | 3.9e-03 ok    |
| 3 tl.dot tile 128x128x64, row order   | 64                    |     77.5 | 0.0e+00 ok    |
| 4 + grouped order (GROUP_M=8)         | 64                    |     75.6 | 0.0e+00 ok    |
| 5 + autotuned                         | -                     |     88.0 | 0.0e+00 ok    |
| cuBLAS (torch.matmul)                 | -                     |     84.4 | 0.0e+00 ok    |
