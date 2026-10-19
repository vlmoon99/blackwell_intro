### 8192^3 matmul on NVIDIA GB10, Triton 3.8.0

| Format          | Bits/value   |   Triton TFLOPS | torch/cuBLAS TFLOPS                     | Error vs exact   | Tensor-core instruction                                                           |
|-----------------|--------------|-----------------|-----------------------------------------|------------------|-----------------------------------------------------------------------------------|
| BF16            | 16           |            96.3 | 97.2                                    | 0.29%            | m16n8k16.row.col.f32.bf16.bf16.f32                                                |
| FP8 per-tensor  | 8            |           186.7 | 197.5                                   | 3.75%            | m16n8k32.row.col.f32.e4m3.e4m3.f32                                                |
| FP8 per-row/col | 8            |           188.0 | 55.5                                    | 3.74%            | m16n8k32.row.col.f32.e4m3.e4m3.f32                                                |
| MXFP8           | 8 + 8/32     |           135.0 | 169.7                                   | 4.15%            | m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 |
| MXFP4           | 4 + 8/32     |           225.7 | refused: Invalid scaling configuration. | 16.22%           | m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 |
| NVFP4, no hints | 4 + 8/16     |           169.7 | –                                       | 13.41%           | m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 |
| NVFP4           | 4 + 8/16     |           233.2 | 322.6                                   | 13.41%           | m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 |
