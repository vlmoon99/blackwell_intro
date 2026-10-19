### Task accuracy vs BF16 on the same questions (paired 95% CI)

| model                   | task   |    n | accuracy   | vs BF16 (paired)   |   BF16 right, model wrong |   BF16 wrong, model right |
|-------------------------|--------|------|------------|--------------------|---------------------------|---------------------------|
| llmc-nvfp4              | gsm8k  |  500 | 93.8%      | -0.2 ± 2.0 pts     |                        14 |                        13 |
| llmc-nvfp4              | mmlu   | 1140 | 69.4%      | -1.8 ± 1.8 pts     |                        65 |                        45 |
| l32-qat-nvfp4           | gsm8k  |  500 | 93.2%      | -0.8 ± 2.1 pts     |                        16 |                        12 |
| l32-qat-nvfp4           | mmlu   | 1140 | 68.7%      | -2.5 ± 1.8 pts     |                        71 |                        43 |
| l32-distill-nvfp4       | gsm8k  |  500 | 93.2%      | -0.8 ± 2.0 pts     |                        15 |                        11 |
| l32-distill-nvfp4       | mmlu   | 1140 | 69.5%      | -1.7 ± 1.9 pts     |                        68 |                        49 |
| l32-qat-merged-bf16     | mmlu   | 1140 | 72.2%      | +1.1 ± 1.5 pts     |                        30 |                        42 |
| l32-distill-merged-bf16 | mmlu   | 1140 | 72.1%      | +1.0 ± 1.2 pts     |                        18 |                        29 |
