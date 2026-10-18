### (a) Low-rank approximation of a 4096×4096 matrix (singular values ∝ i^-0.8)

|   rank r |   energy kept % |   rel. error ‖W−W_r‖/‖W‖ |   params (B·A) |   % of full W |
|----------|-----------------|--------------------------|----------------|---------------|
|        8 |           80.22 |                  0.4448  |          65536 |        0.3906 |
|       32 |           91.42 |                  0.2929  |         262144 |        1.562  |
|      128 |           96.52 |                  0.1865  |        1048576 |        6.25   |
|      512 |           98.76 |                  0.1112  |        4194304 |       25      |
|     1024 |           99.35 |                  0.08039 |        8388608 |       50      |
|     2048 |           99.74 |                  0.05069 |       16777216 |      100      |

### LoRA adapter size: ΔW = B·A with B [d_out, r], A [r, d_in]

| layer                           |   rank |   LoRA params |   % of layer |
|---------------------------------|--------|---------------|--------------|
| Qwen3-8B q_proj 4096×4096       |      8 |         65536 |       0.3906 |
| Qwen3-8B q_proj 4096×4096       |     16 |        131072 |       0.7812 |
| Qwen3-8B q_proj 4096×4096       |     64 |        524288 |       3.125  |
| Qwen3-8B mlp up_proj 12288×4096 |      8 |        131072 |       0.2604 |
| Qwen3-8B mlp up_proj 12288×4096 |     16 |        262144 |       0.5208 |
| Qwen3-8B mlp up_proj 12288×4096 |     64 |       1048576 |       2.083  |

### (b) 4-bit W·x (W and X both quantized) with 8 outlier input channels ×50

| activations X    |   max |x| |   rms x |   max/rms |   rotation error (fp32) |   INT4 per-row W·x error % |   NVFP4 W·x error % |
|------------------|-----------|---------|-----------|-------------------------|----------------------------|---------------------|
| plain            |     189.2 |   2.452 |     77.17 |               0         |                      43.79 |               11.78 |
| Hadamard-rotated |      11.7 |   2.452 |      4.77 |               1.605e-06 |                      20.47 |               13.67 |

### (c) Causal attention: einsum vs F.scaled_dot_product_attention

| shape [B,H,S,D]   |   max |diff| | rows of P sum to 1   |   matmul FLOPs (2 matmuls) |
|-------------------|--------------|----------------------|----------------------------|
| [2,8,256,64]      |    1.311e-06 | True                 |                  268435456 |
