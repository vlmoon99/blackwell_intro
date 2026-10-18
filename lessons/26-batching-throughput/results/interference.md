### 16 users decoding, a 4,096-token prompt arrives (BF16)

|   max tokens per step |   users decoding |   long prompt |   inject at step |   median step ms before |   longest step ms while prefilling |   steps until the long prompt's first token |   ms until the long prompt's first token |
|-----------------------|------------------|---------------|------------------|-------------------------|------------------------------------|---------------------------------------------|------------------------------------------|
|                  8192 |               16 |          4096 |               60 |                    68.9 |                              878.7 |                                           1 |                                    951.3 |
|                  2048 |               16 |          4096 |               60 |                    68.8 |                              471.3 |                                           3 |                                   1076.5 |
|                   512 |               16 |          4096 |               60 |                    68.8 |                              134.4 |                                           9 |                                   1182.4 |
