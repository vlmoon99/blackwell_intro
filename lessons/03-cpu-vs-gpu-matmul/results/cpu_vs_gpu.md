### FP32 matmul: Python vs CPU vs GPU

| engine                         |     N |   GFLOPS |   time ms |
|--------------------------------|-------|----------|-----------|
| pure Python, 1 core            |   128 |      0.1 |      52.8 |
| NumPy BLAS, Grace CPU 20 cores |  1024 |    774.6 |       2.8 |
| NumPy BLAS, Grace CPU 20 cores |  4096 |    804.9 |     170.8 |
| NumPy BLAS, Grace CPU 20 cores |  8192 |    839.0 |    1310.5 |
| GPU FP32 (CUDA cores)          |  1024 |  16054.0 |       0.1 |
| GPU FP32 (CUDA cores)          |  4096 |  18213.1 |       7.5 |
| GPU FP32 (CUDA cores)          |  8192 |  19536.3 |      56.3 |
| GPU FP32 (CUDA cores)          | 16384 |  19289.6 |     456.0 |
