### KV cache capacity (napkin, BF16 KV cache, 3 GiB overhead assumed)

| format   |   gpu_memory_utilization |   KV cache GiB |   KV tokens |   users at 4096 tokens |
|----------|--------------------------|----------------|-------------|------------------------|
| BF16     |                     0.45 |          36.42 |      265202 |                     64 |
| FP8      |                     0.45 |          42.82 |      311805 |                     76 |
| NVFP4    |                     0.45 |          45.72 |      332922 |                     81 |
| BF16     |                     0.85 |          85.06 |      619388 |                    151 |
| FP8      |                     0.85 |          91.46 |      665991 |                    162 |
| NVFP4    |                     0.85 |          94.36 |      687108 |                    167 |
