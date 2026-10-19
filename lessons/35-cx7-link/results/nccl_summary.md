### NCCL between the two Sparks' GPUs: latency and bus bandwidth

| transport             | op         |   8 B latency (µs) |   8 MiB busbw (GB/s) |   peak busbw (GB/s) | peak at   |   peak (Gb/s) |
|-----------------------|------------|--------------------|----------------------|---------------------|-----------|---------------|
| NCCL RDMA, both rails | all_reduce |              16.78 |                18.09 |               22.81 | 512 MiB   |        182.49 |
| NCCL RDMA, both rails | all_gather |              13.75 |                15.81 |               19.07 | 32 MiB    |        152.58 |
| NCCL RDMA, both rails | send/recv  |              22.86 |                21.29 |               23.49 | 512 MiB   |        187.94 |
| NCCL RDMA, one rail   | all_reduce |              26.90 |                11.05 |               13.64 | 512 MiB   |        109.11 |
| NCCL RDMA, one rail   | all_gather |              17.51 |                11.13 |               12.14 | 512 MiB   |         97.10 |
| NCCL RDMA, one rail   | send/recv  |              24.78 |                12.58 |               13.26 | 512 MiB   |        106.08 |
| NCCL TCP sockets      | all_reduce |             204.99 |                 1.52 |                1.98 | 512 MiB   |         15.83 |
| NCCL TCP sockets      | all_gather |              28.55 |                 1.54 |                1.94 | 512 MiB   |         15.52 |
| NCCL TCP sockets      | send/recv  |              22.78 |                 4.55 |                5.13 | 2 MiB     |         41.02 |
