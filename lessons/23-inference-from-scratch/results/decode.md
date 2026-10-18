### Decode: one new token, batch 1, BF16

|   context | mode                                    |   ms / token |   tok/s |   bound ms (bytes / 245 GB/s) |   % of bound |   KV cache read MB |
|-----------|-----------------------------------------|--------------|---------|-------------------------------|--------------|--------------------|
|       128 | no cache (recompute all)                |         98.4 |    10.2 |                          61.9 |         62.9 |               19.0 |
|       128 | KV cache                                |         76.9 |    13.0 |                          61.9 |         80.4 |               19.0 |
|       128 | KV cache + CUDA graph                   |         73.6 |    13.6 |                          61.9 |         84.1 |               19.0 |
|       512 | no cache (recompute all)                |        152.6 |     6.6 |                          62.1 |         40.7 |               75.6 |
|       512 | KV cache                                |         77.1 |    13.0 |                          62.1 |         80.6 |               75.6 |
|       512 | KV cache + CUDA graph                   |         75.0 |    13.3 |                          62.1 |         82.8 |               75.6 |
|      1024 | no cache (recompute all)                |        277.8 |     3.6 |                          62.4 |         22.5 |              151.1 |
|      1024 | KV cache                                |         77.7 |    12.9 |                          62.4 |         80.3 |              151.1 |
|      1024 | KV cache + CUDA graph                   |         76.1 |    13.1 |                          62.4 |         82.0 |              151.1 |
|      2048 | no cache (recompute all)                |        597.1 |     1.7 |                          63.0 |         10.6 |              302.1 |
|      2048 | KV cache                                |         78.3 |    12.8 |                          63.0 |         80.5 |              302.1 |
|      2048 | KV cache + CUDA graph                   |         78.1 |    12.8 |                          63.0 |         80.7 |              302.1 |
|      4096 | no cache (recompute all)                |       1202.3 |     0.8 |                          64.2 |          5.3 |              604.1 |
|      4096 | KV cache                                |         79.6 |    12.6 |                          64.2 |         80.8 |              604.1 |
|      4096 | KV cache + CUDA graph                   |         82.0 |    12.2 |                          64.2 |         78.4 |              604.1 |
|       128 | KV cache + CUDA graph, 4096-slot bucket |         82.0 |    12.2 |                          61.9 |         75.5 |              604.0 |
