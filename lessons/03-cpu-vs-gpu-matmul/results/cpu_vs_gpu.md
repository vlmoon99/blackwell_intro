### FP32 matmul: Python vs CPU vs GPU

| engine                         |     N |   GFLOPS |   time ms |
|--------------------------------|-------|----------|-----------|
| pure Python, 1 core            |   128 |      0.1 |      52.6 |
| NumPy BLAS, Grace CPU 20 cores |  1024 |    364.6 |       5.9 |
| NumPy BLAS, Grace CPU 20 cores |  4096 |    704.4 |     195.1 |
| NumPy BLAS, Grace CPU 20 cores |  8192 |    761.4 |    1444.0 |
| GPU FP32 (CUDA cores)          |  1024 |  16473.3 |       0.1 |
| GPU FP32 (CUDA cores)          |  4096 |  16894.8 |       8.1 |
| GPU FP32 (CUDA cores)          |  8192 |  17817.7 |      61.7 |
| GPU FP32 (CUDA cores)          | 16384 |  17722.7 |     496.3 |
