### all_reduce time vs message size

| transport             | op         | message   |   time (µs) |   busbw (GB/s) |
|-----------------------|------------|-----------|-------------|----------------|
| NCCL RDMA, both rails | all_reduce | 8 B       |       16.78 |           0.00 |
| NCCL RDMA, both rails | all_reduce | 32 B      |       15.43 |           0.00 |
| NCCL RDMA, both rails | all_reduce | 128 B     |       13.58 |           0.01 |
| NCCL RDMA, both rails | all_reduce | 512 B     |       16.46 |           0.03 |
| NCCL RDMA, both rails | all_reduce | 2 KiB     |       13.13 |           0.16 |
| NCCL RDMA, both rails | all_reduce | 8 KiB     |       24.85 |           0.33 |
| NCCL RDMA, both rails | all_reduce | 32 KiB    |       26.40 |           1.24 |
| NCCL RDMA, both rails | all_reduce | 128 KiB   |       42.28 |           3.10 |
| NCCL RDMA, both rails | all_reduce | 512 KiB   |      402.65 |           1.30 |
| NCCL RDMA, both rails | all_reduce | 2 MiB     |      302.00 |           6.94 |
| NCCL RDMA, both rails | all_reduce | 8 MiB     |      463.73 |          18.09 |
| NCCL RDMA, both rails | all_reduce | 32 MiB    |     1495.68 |          22.43 |
| NCCL RDMA, both rails | all_reduce | 128 MiB   |     6992.89 |          19.19 |
| NCCL RDMA, both rails | all_reduce | 512 MiB   |    23535.02 |          22.81 |
| NCCL RDMA, one rail   | all_reduce | 8 B       |       26.90 |           0.00 |
| NCCL RDMA, one rail   | all_reduce | 32 B      |       14.91 |           0.00 |
| NCCL RDMA, one rail   | all_reduce | 128 B     |       13.03 |           0.01 |
| NCCL RDMA, one rail   | all_reduce | 512 B     |       16.35 |           0.03 |
| NCCL RDMA, one rail   | all_reduce | 2 KiB     |       17.37 |           0.12 |
| NCCL RDMA, one rail   | all_reduce | 8 KiB     |       20.87 |           0.39 |
| NCCL RDMA, one rail   | all_reduce | 32 KiB    |       22.62 |           1.45 |
| NCCL RDMA, one rail   | all_reduce | 128 KiB   |       42.25 |           3.10 |
| NCCL RDMA, one rail   | all_reduce | 512 KiB   |      304.50 |           1.72 |
| NCCL RDMA, one rail   | all_reduce | 2 MiB     |      315.30 |           6.65 |
| NCCL RDMA, one rail   | all_reduce | 8 MiB     |      758.82 |          11.05 |
| NCCL RDMA, one rail   | all_reduce | 32 MiB    |     2598.71 |          12.91 |
| NCCL RDMA, one rail   | all_reduce | 128 MiB   |    10458.57 |          12.83 |
| NCCL RDMA, one rail   | all_reduce | 512 MiB   |    39363.34 |          13.64 |
| NCCL TCP sockets      | all_reduce | 8 B       |      204.99 |           0.00 |
| NCCL TCP sockets      | all_reduce | 32 B      |      237.70 |           0.00 |
| NCCL TCP sockets      | all_reduce | 128 B     |      234.06 |           0.00 |
| NCCL TCP sockets      | all_reduce | 512 B     |      248.22 |           0.00 |
| NCCL TCP sockets      | all_reduce | 2 KiB     |       88.53 |           0.02 |
| NCCL TCP sockets      | all_reduce | 8 KiB     |      212.35 |           0.04 |
| NCCL TCP sockets      | all_reduce | 32 KiB    |      612.46 |           0.05 |
| NCCL TCP sockets      | all_reduce | 128 KiB   |      609.09 |           0.22 |
| NCCL TCP sockets      | all_reduce | 512 KiB   |     1568.03 |           0.33 |
| NCCL TCP sockets      | all_reduce | 2 MiB     |     2697.18 |           0.78 |
| NCCL TCP sockets      | all_reduce | 8 MiB     |     5512.48 |           1.52 |
| NCCL TCP sockets      | all_reduce | 32 MiB    |    18310.69 |           1.83 |
| NCCL TCP sockets      | all_reduce | 128 MiB   |    68599.20 |           1.96 |
| NCCL TCP sockets      | all_reduce | 512 MiB   |   271380.46 |           1.98 |
