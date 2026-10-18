### Weights vs activations: where W4A4's damage comes from (exact KL, fake quant)

| weights                   | activations   |   KL select |   KL check |
|---------------------------|---------------|-------------|------------|
| BF16                      | NVFP4         |      0.0676 |     0.0549 |
| NVFP4                     | BF16          |      0.0742 |     0.0649 |
| NVFP4                     | NVFP4         |      0.1328 |     0.1212 |
| NVFP4 importance-weighted | BF16          |      0.0531 |     0.0450 |
| NVFP4 importance-weighted | NVFP4         |      0.1156 |     0.0957 |
