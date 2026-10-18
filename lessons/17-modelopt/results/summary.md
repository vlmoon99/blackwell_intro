### Quantization (ModelOpt, Qwen3-8B)

| format | calibration | calibrate s | export s | peak GPU memory GB | quantized linears | weights GB | vs BF16 |
|---|---|---|---|---|---|---|---|
| FP8 | 512 × 512 tokens | 98.0 | 69.2 | 18.3 | 252 / 253 | 9.44 | 1.74× smaller |
| NVFP4 | 512 × 512 tokens | 98.5 | 47.5 | 18.3 | 252 / 253 | 6.40 | 2.56× smaller |
| NVFP4-AWQ | 512 × 512 tokens | 1390.4 | 58.3 | 18.3 | 252 / 253 | 6.40 | 2.56× smaller |

### vLLM load and decode speed

| model | weights GB | vLLM load s | decode tok/s (1 stream) | × BF16 |
|---|---|---|---|---|
| BF16 (original) | 16.38 | 192.8 | 14.4 | 1.00 |
| FP8 | 9.44 | 247.5 | 26.8 | 1.86 |
| NVFP4 | 6.40 | 174.5 | 40.1 | 2.78 |
| NVFP4-AWQ | 6.40 | refused | - | - |
| NVFP4-AWQ, o_proj swapped (fold_awq.py) | 6.40 | 179.8 | 39.8 | 2.76 |
