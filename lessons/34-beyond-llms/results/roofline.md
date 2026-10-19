### On the GB10 roofline (peak 97.5 TFLOPS BF16 from lesson 02, 245 GB/s, ridge 398 FLOP/byte)

| workload                                |   GFLOP per call |   weight GB |   FLOP per byte | bound by   |   napkin ms per call |
|-----------------------------------------|------------------|-------------|-----------------|------------|----------------------|
| LLM decode, 1 user (Qwen3-8B)           |             13.9 |        13.9 |             1.0 | memory     |                 56.7 |
| LLM decode, 32 users (Qwen3-8B)         |            444.8 |        13.9 |            32.0 | memory     |                 56.7 |
| LLM prefill, 512 tokens (Qwen3-8B)      |           7116.8 |        13.9 |           512.0 | compute    |                 73.0 |
| Embedding batch, 64 x 300 tokens (0.6B) |          16896.0 |         0.9 |         19200.0 | compute    |                173.4 |
| Whisper encoder, 30 s audio (0.64B)     |           1920.0 |         1.3 |          1500.0 | compute    |                 19.7 |
| SDXL UNet, 1 step, 512 px (2.6B)        |           1589.0 |         5.1 |           309.5 | memory     |                 21.0 |
| SDXL UNet, 1 step, 1024 px (2.6B)       |           6761.2 |         5.1 |          1317.0 | compute    |                 69.4 |
