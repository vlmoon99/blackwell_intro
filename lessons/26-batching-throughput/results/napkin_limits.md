### Where the curve bends, and its ceiling (napkin, BF16 KV cache)

| format   |   context |   KV MB per user |   users where KV read = weight read | per-user cost   |   ceiling tok/s (many users) |
|----------|-----------|------------------|-------------------------------------|-----------------|------------------------------|
| BF16     |       256 |             37.7 |                               400.0 | FLOPs           |                       5903.6 |
| FP8      |       256 |             37.7 |                               219.9 | KV bytes        |                       6908.8 |
| NVFP4    |       256 |             37.7 |                               137.8 | KV bytes        |                       6908.8 |
| BF16     |      1024 |            151.0 |                               100.0 | KV bytes        |                       1727.2 |
| FP8      |      1024 |            151.0 |                                55.0 | KV bytes        |                       1727.2 |
| NVFP4    |      1024 |            151.0 |                                34.4 | KV bytes        |                       1727.2 |
| BF16     |      4096 |            604.0 |                                25.0 | KV bytes        |                        431.8 |
| FP8      |      4096 |            604.0 |                                13.7 | KV bytes        |                        431.8 |
| NVFP4    |      4096 |            604.0 |                                 8.6 | KV bytes        |                        431.8 |
