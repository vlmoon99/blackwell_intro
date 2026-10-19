### Capstone: the biggest model, one Spark vs two, vs the 8B in BF16

| model                          | setup          |   weights GB | GSM8K      | MMLU       |   tok/s 1 user |   tok/s 32 users | GSM8K vs 8B (paired)   | MMLU vs 8B (paired)   |
|--------------------------------|----------------|--------------|------------|------------|----------------|------------------|------------------------|-----------------------|
| Qwen3-8B BF16                  | 1 Spark        |         16.4 | 93.8 ± 2.1 | 70.2 ± 2.7 |           13.7 |            409.1 |                        |                       |
| Qwen3.6-35B-A3B NVFP4 (NVIDIA) | 1 Spark        |         22.0 | 96.0 ± 1.7 | 83.8 ± 2.1 |           77.8 |            492.9 | +2.2 ± 2.0             | +13.6 ± 2.5           |
| Qwen3.6-35B-A3B NVFP4 (NVIDIA) | 2 Sparks, TP=2 |         22.0 | 96.2 ± 1.7 | 84.1 ± 2.1 |          109.0 |            754.9 | +2.4 ± 2.0             | +13.9 ± 2.5           |
