### 5. Error of every format on real and random weights

| tensor        | format (bits/value)     | weight rel. error   |   SNR dB | cosine   | output rel. error (W·x)   |
|---------------|-------------------------|---------------------|----------|----------|---------------------------|
| L0.q_proj     | INT8 per-tensor (8)     | 4.81%               |     26.4 | 0.99885  | 4.81%                     |
| L0.q_proj     | INT8 per-channel (8)    | 0.91%               |     40.9 | 0.99996  | 0.91%                     |
| L0.q_proj     | FP8 E4M3 per-tensor (8) | 2.65%               |     31.5 | 0.99965  | 2.65%                     |
| L0.q_proj     | FP8 E5M2 per-tensor (8) | 5.27%               |     25.6 | 0.99861  | 5.27%                     |
| L0.q_proj     | MXFP4 (4.25)            | 11.60%              |     18.7 | 0.99329  | 11.62%                    |
| L0.q_proj     | NVFP4 (4.5)             | 9.50%               |     20.4 | 0.99548  | 9.51%                     |
| L0.down_proj  | INT8 per-tensor (8)     | 7.37%               |     22.7 | 0.99729  | 7.37%                     |
| L0.down_proj  | INT8 per-channel (8)    | 1.08%               |     39.3 | 0.99994  | 1.08%                     |
| L0.down_proj  | FP8 E4M3 per-tensor (8) | 2.65%               |     31.6 | 0.99965  | 2.65%                     |
| L0.down_proj  | FP8 E5M2 per-tensor (8) | 5.27%               |     25.6 | 0.99861  | 5.27%                     |
| L0.down_proj  | MXFP4 (4.25)            | 11.81%              |     18.6 | 0.99308  | 11.81%                    |
| L0.down_proj  | NVFP4 (4.5)             | 9.47%               |     20.5 | 0.99551  | 9.48%                     |
| L18.q_proj    | INT8 per-tensor (8)     | 3.74%               |     28.5 | 0.99930  | 3.74%                     |
| L18.q_proj    | INT8 per-channel (8)    | 1.00%               |     40.0 | 0.99995  | 1.00%                     |
| L18.q_proj    | FP8 E4M3 per-tensor (8) | 2.65%               |     31.5 | 0.99965  | 2.65%                     |
| L18.q_proj    | FP8 E5M2 per-tensor (8) | 5.27%               |     25.6 | 0.99861  | 5.27%                     |
| L18.q_proj    | MXFP4 (4.25)            | 11.73%              |     18.6 | 0.99315  | 11.74%                    |
| L18.q_proj    | NVFP4 (4.5)             | 9.48%               |     20.5 | 0.99551  | 9.47%                     |
| L18.down_proj | INT8 per-tensor (8)     | 10.43%              |     19.6 | 0.99461  | 10.43%                    |
| L18.down_proj | INT8 per-channel (8)    | 1.23%               |     38.2 | 0.99992  | 1.23%                     |
| L18.down_proj | FP8 E4M3 per-tensor (8) | 2.65%               |     31.5 | 0.99965  | 2.65%                     |
| L18.down_proj | FP8 E5M2 per-tensor (8) | 5.28%               |     25.6 | 0.99861  | 5.28%                     |
| L18.down_proj | MXFP4 (4.25)            | 11.86%              |     18.5 | 0.99301  | 11.85%                    |
| L18.down_proj | NVFP4 (4.5)             | 9.45%               |     20.5 | 0.99553  | 9.44%                     |
| Gaussian      | INT8 per-tensor (8)     | 1.23%               |     38.2 | 0.99992  | 1.23%                     |
| Gaussian      | INT8 per-channel (8)    | 0.87%               |     41.2 | 0.99996  | 0.87%                     |
| Gaussian      | FP8 E4M3 per-tensor (8) | 2.65%               |     31.5 | 0.99965  | 2.65%                     |
| Gaussian      | FP8 E5M2 per-tensor (8) | 5.27%               |     25.6 | 0.99861  | 5.27%                     |
| Gaussian      | MXFP4 (4.25)            | 11.80%              |     18.6 | 0.99309  | 11.80%                    |
| Gaussian      | NVFP4 (4.5)             | 9.51%               |     20.4 | 0.99548  | 9.50%                     |
