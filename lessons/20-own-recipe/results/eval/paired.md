### Task accuracy vs BF16 on the same questions (paired 95% CI)

| model           | task   |    n | accuracy   | vs BF16 (paired)   |   BF16 right, model wrong |   BF16 wrong, model right |
|-----------------|--------|------|------------|--------------------|---------------------------|---------------------------|
| llmc-nvfp4      | gsm8k  |  500 | 93.8%      | -0.2 ± 2.0 pts     |                        14 |                        13 |
| llmc-nvfp4      | mmlu   | 1140 | 69.4%      | -1.8 ± 1.8 pts     |                        65 |                        45 |
| own-imatrix     | gsm8k  |  500 | 93.6%      | -0.4 ± 1.8 pts     |                        12 |                        10 |
| own-imatrix     | mmlu   | 1140 | 68.6%      | -2.5 ± 1.8 pts     |                        67 |                        38 |
| own-mixed       | gsm8k  |  500 | 93.6%      | -0.4 ± 1.8 pts     |                        12 |                        10 |
| own-mixed       | mmlu   | 1140 | 68.6%      | -2.5 ± 1.6 pts     |                        59 |                        30 |
| llmc-nvfp4a16   | gsm8k  |  500 | 95.2%      | +1.2 ± 1.8 pts     |                         7 |                        13 |
| llmc-nvfp4a16   | mmlu   | 1140 | 68.3%      | -2.8 ± 1.6 pts     |                        59 |                        27 |
| own-imatrix-a16 | gsm8k  |  500 | 16.8%      | -77.2 ± 3.7 pts    |                       386 |                         0 |
| own-imatrix-a16 | mmlu   | 1140 | 24.2%      | -46.9 ± 3.5 pts    |                       603 |                        68 |
