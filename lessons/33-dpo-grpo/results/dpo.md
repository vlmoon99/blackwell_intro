### DPO on Qwen/Qwen3-1.7B: 300 held-out preference pairs, 60 generations

| model            |   reward accuracy |   mean margin |   prefers chosen (per-token log-prob) |   mean answer tokens |   answers cut at 512 |   KL to reference (nats/answer) |
|------------------|-------------------|---------------|---------------------------------------|----------------------|----------------------|---------------------------------|
| base (reference) |                   |         0.000 |                                 0.617 |              232.350 |                   16 |                           0.000 |
| after DPO        |             0.743 |         0.907 |                                 0.643 |              219.717 |                   14 |                          -0.112 |
