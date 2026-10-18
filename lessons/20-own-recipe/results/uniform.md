### One format everywhere (weights only, exact KL, 8x512 tokens per set)

| format (all 252 linears)            |   linear weights GB |   KL select |   KL check |
|-------------------------------------|---------------------|-------------|------------|
| FP8                                 |              6.9458 |      0.0071 |     0.0057 |
| NVFP4                               |              3.9070 |      0.0742 |     0.0649 |
| NVFP4 + MSE scale search            |              3.9070 |      0.0703 |     0.0638 |
| NVFP4 + importance-weighted search  |              3.9070 |      0.0531 |     0.0450 |
| MXFP4                               |              3.6899 |      0.1759 |     0.1433 |
| INT4 g128                           |              3.5814 |      0.1720 |     0.1446 |
| sum of the 252 single-layer KLs (A) |                     |      0.2854 |            |
