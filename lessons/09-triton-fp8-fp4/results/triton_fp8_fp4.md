### 8192^3 matmul on NVIDIA GB10, Triton 3.8.0

| Format          | Bits/value   |   Triton TFLOPS | torch/cuBLAS TFLOPS                     | Error vs exact   | Tensor-core instruction                                                           |
|-----------------|--------------|-----------------|-----------------------------------------|------------------|-----------------------------------------------------------------------------------|
| BF16            | 16           |            94.0 | 94.0                                    | 0.29%            | m16n8k16.row.col.f32.bf16.bf16.f32                                                |
| FP8 per-tensor  | 8            |           181.7 | 192.7                                   | 3.75%            | m16n8k32.row.col.f32.e4m3.e4m3.f32                                                |
| FP8 per-row/col | 8            |           183.7 | 57.3                                    | 3.74%            | m16n8k32.row.col.f32.e4m3.e4m3.f32                                                |
| MXFP8           | 8 + 8/32     |           134.2 | 164.6                                   | 4.15%            | m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 |
| MXFP4           | 4 + 8/32     |           220.9 | refused: Invalid scaling configuration. | 16.22%           | m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 |
| NVFP4, no hints | 4 + 8/16     |           167.8 | –                                       | 13.41%           | m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 |
| NVFP4           | 4 + 8/16     |           232.4 | 311.5                                   | 13.41%           | m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 |
