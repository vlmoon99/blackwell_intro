### KV cache capacity at gpu_memory_utilization 0.45 (from vLLM's log)

| format   | KV cache   |   weights GiB (vLLM) |   KV cache tokens (vLLM) |   users at 4096 tokens |   napkin users at 4096 (BF16 KV) |   napkin users at 4096 (this KV) |
|----------|------------|----------------------|--------------------------|------------------------|----------------------------------|----------------------------------|
| BF16     | auto       |                 15.3 |                   262608 |                     64 |                               64 |                               64 |
| FP8      | auto       |                  8.9 |                   313024 |                     76 |                               76 |                               76 |
| NVFP4    | fp8_e4m3   |                  6.0 |                   681600 |                    166 |                               81 |                              162 |
