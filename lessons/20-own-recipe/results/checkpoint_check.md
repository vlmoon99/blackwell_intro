### Stored NVFP4 weights, dequantized by us, exact KL vs BF16 (weights only)

| checkpoint                             |   KL select |   KL check |
|----------------------------------------|-------------|------------|
| models/qwen3-8b-nvfp4a16               |      0.0754 |     0.0638 |
| models/qwen3-8b-own-imatrix-a16        |      2.2525 |     2.1021 |
| models/qwen3-8b-own-imatrix-a16-norm3  |      0.0652 |     0.0597 |
| models/qwen3-8b-own-imatrix-a16-norm3x |      0.0653 |     0.0598 |
