### Task accuracy vs BF16 on the same questions (paired 95% CI)

| model            | task   |    n | accuracy   | vs BF16 (paired)   |   BF16 right, model wrong |   BF16 wrong, model right |
|------------------|--------|------|------------|--------------------|---------------------------|---------------------------|
| banking77-merged | gsm8k  |  500 | 93.8%      | -0.2 ± 1.8 pts     |                        11 |                        10 |
| banking77-merged | mmlu   | 1140 | 75.0%      | +3.9 ± 2.0 pts     |                        47 |                        91 |
