### Task accuracy vs BF16 on the same questions (paired 95% CI)

| model        | task   |    n | accuracy   | vs BF16 (paired)   |   BF16 right, model wrong |   BF16 wrong, model right |
|--------------|--------|------|------------|--------------------|---------------------------|---------------------------|
| fp8-qwen     | gsm8k  |  500 | 95.0%      | +1.0 ± 1.8 pts     |                         8 |                        13 |
| fp8-qwen     | mmlu   | 1140 | 70.8%      | -0.4 ± 1.1 pts     |                        24 |                        20 |
| nvfp4-nvidia | gsm8k  |  500 | 93.4%      | -0.6 ± 1.8 pts     |                        12 |                         9 |
| nvfp4-nvidia | mmlu   | 1140 | 67.4%      | -3.8 ± 1.8 pts     |                        80 |                        37 |
