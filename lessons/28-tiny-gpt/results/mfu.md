### Throughput and MFU (peak = 97.5 BF16 TFLOPS measured in lesson 02)

| setup                   | model         |   tokens per step |   tokens/s |   TFLOPS |   MFU % |   peak memory GB |
|-------------------------|---------------|-------------------|------------|----------|---------|------------------|
| FP32, eager             | base (57 M)   |              8192 |    21907.7 |      8.3 |     8.5 |              5.5 |
| BF16 autocast, eager    | base (57 M)   |              8192 |    45599.1 |     17.3 |    17.7 |              3.8 |
| BF16, torch.compile     | base (57 M)   |              8192 |    87386.4 |     33.1 |    34.0 |              3.1 |
| BF16, compile, batch 64 | base (57 M)   |             32768 |    93594.0 |     35.4 |    36.4 |              9.7 |
| BF16, compile, batch 32 | large (152 M) |             16384 |    40135.9 |     39.7 |    40.7 |             10.9 |
