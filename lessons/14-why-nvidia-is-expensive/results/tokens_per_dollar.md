### 4. Qwen3-30B-A3B decode economics (ctx 4096, 3-year amortisation, $0.15/kWh, 100% utilisation)

| chip             | format   | 1 user tok/s   |   users that fit | limit   | all users tok/s   | own: $/h   | own: M tok per $   | rent: $/h (median)   | rent: M tok per $   | M tok per kWh (all users)   |
|------------------|----------|----------------|------------------|---------|-------------------|------------|--------------------|----------------------|---------------------|-----------------------------|
| H100 SXM         | FP8      | 893            |              103 | memory  | 4,794             | 1.15       | 15.0               | 4.20                 | 4.1                 | 24.7                        |
| B200             | NVFP4    | 3,367          |              359 | memory  | 17,094            | 1.48       | 41.5               | 8.19                 | 7.5                 | 61.5                        |
| DGX Spark (GB10) | NVFP4    | 109            |              242 | memory  | 528               | 0.20       | 9.5                | -                    | -                   | 13.6                        |
