### Quantizing Qwen3-8B with llm-compressor 0.13.0

| scheme | calibration | quantize time (s) | peak GPU memory (GB) | peak machine memory added (GB) | size on disk (GB) |
|---|---|---|---|---|---|
| W4A16 INT4 g128, round-to-nearest | none | 2.5 | 17.0 | 34.3 | 6.08 |
| W4A16 INT4 g128, GPTQ | 512 x 2048 tokens of HuggingFaceH4/ultrachat_200k | 1731.2 | 19.3 | 33.7 | 6.08 |
| NVFP4 weights, BF16 activations | none | 4.0 | 19.5 | 33.7 | 6.41 |
| NVFP4 weights + activations (W4A4) | 512 x 2048 tokens of HuggingFaceH4/ultrachat_200k | 681.7 | 18.7 | 32.8 | 6.41 |
| FP8 weights (per channel) + dynamic FP8 activations (per token) | none | 2.7 | 16.7 | 32.8 | 9.45 |
