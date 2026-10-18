### (b) Decode upper bound, tokens/s for 1 user (computed: BW 217 GB/s measured, BF16 KV cache, all-reduce latency 20 µs ASSUMED)

| model         | format   | weights   | 1 Spark @4k   |   2 Sparks TP=2 @4k | 1 Spark @32k   |   2 Sparks TP=2 @32k | TP comm/token   |
|---------------|----------|-----------|---------------|---------------------|----------------|----------------------|-----------------|
| Qwen3-8B      | BF16     | 16 GB     | 14            |                  27 | 11             |                   21 | 1.46 ms         |
| Qwen3-8B      | FP8      | 8 GB      | 27            |                  49 | 17             |                   33 | 1.46 ms         |
| Qwen3-8B      | NVFP4    | 5 GB      | 45            |                  79 | 24             |                   45 | 1.46 ms         |
| Qwen3-30B-A3B | BF16     | 61 GB     | 33            |                  59 | 23             |                   43 | 1.94 ms         |
| Qwen3-30B-A3B | FP8      | 31 GB     | 63            |                 101 | 35             |                   61 | 1.94 ms         |
| Qwen3-30B-A3B | NVFP4    | 17 GB     | 103           |                 147 | 44             |                   75 | 1.94 ms         |
| Llama-3-70B   | BF16     | 141 GB    | doesn't fit   |                   3 | doesn't fit    |                    3 | 3.30 ms         |
| Llama-3-70B   | FP8      | 71 GB     | 3             |                   6 | 3              |                    5 | 3.30 ms         |
| Llama-3-70B   | NVFP4    | 40 GB     | 5             |                  10 | 4              |                    8 | 3.30 ms         |
