### Task accuracy vs BF16 on the same questions (paired 95% CI)

| model              | task   |    n | accuracy   | vs BF16 (paired)   |   BF16 right, model wrong |   BF16 wrong, model right |
|--------------------|--------|------|------------|--------------------|---------------------------|---------------------------|
| fp8-qwen           | gsm8k  |  500 | 95.0%      | +1.0 ± 1.8 pts     |                         8 |                        13 |
| fp8-qwen           | mmlu   | 1140 | 70.8%      | -0.4 ± 1.1 pts     |                        24 |                        20 |
| modelopt-fp8       | gsm8k  |  500 | 94.0%      | +0.0 ± 1.8 pts     |                        10 |                        10 |
| modelopt-fp8       | mmlu   | 1140 | 71.8%      | +0.7 ± 1.2 pts     |                        20 |                        28 |
| llmc-fp8-dynamic   | gsm8k  |  500 | 95.2%      | +1.2 ± 1.5 pts     |                         4 |                        10 |
| llmc-fp8-dynamic   | mmlu   | 1140 | 71.3%      | +0.2 ± 1.0 pts     |                        16 |                        18 |
| nvfp4-nvidia       | gsm8k  |  500 | 93.4%      | -0.6 ± 1.8 pts     |                        12 |                         9 |
| nvfp4-nvidia       | mmlu   | 1140 | 67.4%      | -3.8 ± 1.8 pts     |                        80 |                        37 |
| modelopt-nvfp4     | gsm8k  |  500 | 92.6%      | -1.4 ± 2.1 pts     |                        18 |                        11 |
| modelopt-nvfp4     | mmlu   | 1140 | 69.1%      | -2.0 ± 1.8 pts     |                        69 |                        46 |
| modelopt-nvfp4-awq | gsm8k  |  500 | 94.0%      | +0.0 ± 1.8 pts     |                        11 |                        11 |
| modelopt-nvfp4-awq | mmlu   | 1140 | 70.4%      | -0.7 ± 1.9 pts     |                        63 |                        55 |
| llmc-nvfp4         | gsm8k  |  500 | 93.8%      | -0.2 ± 2.0 pts     |                        14 |                        13 |
| llmc-nvfp4         | mmlu   | 1140 | 69.4%      | -1.8 ± 1.8 pts     |                        65 |                        45 |
| llmc-nvfp4a16      | gsm8k  |  500 | 95.2%      | +1.2 ± 1.8 pts     |                         7 |                        13 |
| llmc-nvfp4a16      | mmlu   | 1140 | 68.3%      | -2.8 ± 1.6 pts     |                        59 |                        27 |
| own-imatrix        | gsm8k  |  500 | 93.6%      | -0.4 ± 1.8 pts     |                        12 |                        10 |
| own-imatrix        | mmlu   | 1140 | 68.6%      | -2.5 ± 1.8 pts     |                        67 |                        38 |
| own-mixed          | gsm8k  |  500 | 93.6%      | -0.4 ± 1.8 pts     |                        12 |                        10 |
| own-mixed          | mmlu   | 1140 | 68.6%      | -2.5 ± 1.6 pts     |                        59 |                        30 |
| own-imatrix-a16    | gsm8k  |  500 | 16.8%      | -77.2 ± 3.7 pts    |                       386 |                         0 |
| own-imatrix-a16    | mmlu   | 1140 | 24.2%      | -46.9 ± 3.5 pts    |                       603 |                        68 |
| llmc-w4a16-rtn     | gsm8k  |  500 | 92.2%      | -1.8 ± 2.0 pts     |                        18 |                         9 |
| llmc-w4a16-rtn     | mmlu   | 1140 | 69.5%      | -1.7 ± 1.9 pts     |                        71 |                        52 |
| llmc-w4a16-gptq    | gsm8k  |  500 | 93.6%      | -0.4 ± 1.8 pts     |                        12 |                        10 |
| llmc-w4a16-gptq    | mmlu   | 1140 | 69.6%      | -1.5 ± 1.8 pts     |                        62 |                        45 |
| exl3-4.0bpw        | gsm8k  |  500 | 94.0%      | +0.0 ± 1.5 pts     |                         7 |                         7 |
| exl3-4.0bpw        | mmlu   | 1140 | 70.9%      | -0.3 ± 1.4 pts     |                        33 |                        30 |
| exl3-4.5bpw        | gsm8k  |  500 | 94.0%      | +0.0 ± 1.8 pts     |                        11 |                        11 |
| exl3-4.5bpw        | mmlu   | 1140 | 70.0%      | -1.1 ± 1.2 pts     |                        29 |                        16 |
