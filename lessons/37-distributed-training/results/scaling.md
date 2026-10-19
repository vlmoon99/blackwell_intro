### Training on one Spark vs two (weak scaling: same batch per GPU)

| model                         | setup          |   tokens/s |   step ms |   scaling vs 1 Spark |   efficiency |   grad sync adds (ms) |   napkin: grads ÷ link (ms) |   peak GB |
|-------------------------------|----------------|------------|-----------|----------------------|--------------|-----------------------|-----------------------------|-----------|
| tiny GPT base (57 M)          | 1 Spark        |   87534.23 |     93.59 |                 1.00 |         1.00 |                       |                             |      3.08 |
| tiny GPT base (57 M)          | 2 Sparks, DDP  |  153148.49 |    106.98 |                 1.75 |         0.87 |                 13.85 |                        9.43 |      3.42 |
| tiny GPT base (57 M)          | 2 Sparks, FSDP |  151400.04 |    108.22 |                 1.73 |         0.86 |                       |                        9.43 |      2.45 |
| tiny GPT large (152 M)        | 1 Spark        |   37973.41 |    215.73 |                 1.00 |         1.00 |                       |                             |      6.59 |
| tiny GPT large (152 M)        | 2 Sparks, DDP  |   64402.71 |    254.40 |                 1.70 |         0.85 |                 38.90 |                       25.18 |      7.11 |
| tiny GPT large (152 M)        | 2 Sparks, FSDP |   63933.11 |    256.27 |                 1.68 |         0.84 |                       |                       25.18 |      5.01 |
| Qwen3-8B LoRA r16 (lesson 30) | 1 Spark        |     534.70 |   6490.51 |                 1.00 |         1.00 |                       |                             |     25.31 |
| Qwen3-8B LoRA r16 (lesson 30) | 2 Sparks, DDP  |    1050.48 |   6598.02 |                 1.96 |         0.98 |                       |                        7.21 |     25.49 |
