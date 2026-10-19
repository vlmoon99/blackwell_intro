### Decode step time: napkin (from lesson 35's NCCL) vs measured

| model                 |   users |   1 Spark ITL ms (measured) |   TP=2 all-reduce time per step ms (napkin) |   TP=2 ITL ms napkin |   TP=2 ITL ms measured |   PP=2 ITL ms napkin (per token) |   PP=2 ITL ms measured |
|-----------------------|---------|-----------------------------|---------------------------------------------|----------------------|------------------------|----------------------------------|------------------------|
| Qwen3-8B BF16         |       1 |                       72.72 |                                        1.79 |                38.15 |                  45.27 |                            72.74 |                  74.36 |
| Qwen3-8B BF16         |       8 |                       69.91 |                                        2.41 |                37.36 |                  39.33 |                            69.94 |                  75.32 |
| Qwen3-8B BF16         |      32 |                       77.32 |                                        9.39 |                48.05 |                  47.97 |                            77.37 |                  82.70 |
| Qwen3.6-35B-A3B NVFP4 |       1 |                       12.84 |                                        1.44 |                 7.86 |                        |                            12.86 |                        |
| Qwen3.6-35B-A3B NVFP4 |       8 |                       26.87 |                                        2.11 |                15.55 |                        |                            26.89 |                        |
| Qwen3.6-35B-A3B NVFP4 |      32 |                       54.08 |                                        3.38 |                30.42 |                        |                            54.14 |                        |
