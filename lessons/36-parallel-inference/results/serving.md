### One Spark vs two (vLLM, lesson 25's client: ~589-token prompt, 256 new tokens)

| model                 | GPUs          |   users |   TTFT ms |   ITL ms |   per-user tok/s |   total tok/s |
|-----------------------|---------------|---------|-----------|----------|------------------|---------------|
| Qwen3-8B BF16         | 2 Sparks, PP2 |       1 |      79.0 |     74.4 |             13.4 |          13.4 |
| Qwen3-8B BF16         | 2 Sparks, PP2 |       8 |     192.8 |     75.3 |             13.1 |         104.4 |
| Qwen3-8B BF16         | 2 Sparks, PP2 |      32 |     249.7 |     82.7 |             12.0 |         382.4 |
| Qwen3-8B BF16         | 1 Spark       |       1 |      78.0 |     72.7 |             13.7 |          13.7 |
| Qwen3-8B BF16         | 1 Spark       |       8 |     160.3 |     69.9 |             14.3 |         113.3 |
| Qwen3-8B BF16         | 1 Spark       |      32 |     292.8 |     77.3 |             12.9 |         409.1 |
| Qwen3-8B BF16         | 2 Sparks, TP2 |       1 |      55.0 |     45.3 |             22.0 |          22.0 |
| Qwen3-8B BF16         | 2 Sparks, TP2 |       8 |     207.6 |     39.3 |             24.8 |         195.0 |
| Qwen3-8B BF16         | 2 Sparks, TP2 |      32 |     231.2 |     48.0 |             20.8 |         656.6 |
| Qwen3.6-35B-A3B NVFP4 | 2 Sparks, PP2 |       1 |     141.4 |     13.1 |             75.3 |          72.5 |
| Qwen3.6-35B-A3B NVFP4 | 2 Sparks, PP2 |       8 |     760.4 |     24.2 |             39.9 |         285.5 |
| Qwen3.6-35B-A3B NVFP4 | 2 Sparks, PP2 |      32 |    1736.7 |     52.7 |             17.2 |         491.0 |
| Qwen3.6-35B-A3B NVFP4 | 1 Spark       |       1 |     128.3 |     12.8 |             77.8 |          75.2 |
| Qwen3.6-35B-A3B NVFP4 | 1 Spark       |       8 |     640.4 |     26.9 |             37.2 |         272.4 |
| Qwen3.6-35B-A3B NVFP4 | 1 Spark       |      32 |    1790.6 |     54.1 |             17.3 |         492.9 |
| Qwen3.6-35B-A3B NVFP4 | 2 Sparks, TP2 |       1 |     123.0 |      9.1 |            109.0 |         104.0 |
| Qwen3.6-35B-A3B NVFP4 | 2 Sparks, TP2 |       8 |     807.4 |     17.2 |             57.2 |         387.5 |
| Qwen3.6-35B-A3B NVFP4 | 2 Sparks, TP2 |      32 |    1221.9 |     33.7 |             26.7 |         754.9 |
