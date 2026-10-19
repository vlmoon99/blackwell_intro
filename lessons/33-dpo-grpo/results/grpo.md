### GRPO on GSM8K: first 300 test questions, greedy

| model                  |   accuracy (strict '####') |   accuracy (lenient, lesson 19) |   mean answer tokens |   answers cut at 400 |   KL to reference (nats/answer) |
|------------------------|----------------------------|---------------------------------|----------------------|----------------------|---------------------------------|
| Qwen/Qwen3-0.6B (base) |                      0.157 |                           0.640 |              229.367 |                   17 |                           0.000 |
| after 80 GRPO steps    |                      0.657 |                           0.660 |              242.783 |                   18 |                          10.127 |
