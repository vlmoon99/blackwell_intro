### 2. Tiled GEMM correctness (output in BF16)

| format   | kernel             |   stages | size   | rel. error vs FP32 reference   |
|----------|--------------------|----------|--------|--------------------------------|
| NVFP4    | v1 plain loads     |        2 | 2048³  | 0.166 %                        |
| NVFP4    | v1 plain loads     |        3 | 2048³  | 0.166 %                        |
| NVFP4    | v1 plain loads     |        4 | 2048³  | 0.166 %                        |
| NVFP4    | v2 + ldmatrix      |        2 | 2048³  | 0.166 %                        |
| NVFP4    | v2 + ldmatrix      |        3 | 2048³  | 0.166 %                        |
| NVFP4    | v2 + ldmatrix      |        4 | 2048³  | 0.166 %                        |
| NVFP4    | v3 + block swizzle |        2 | 2048³  | 0.166 %                        |
| NVFP4    | v3 + block swizzle |        3 | 2048³  | 0.166 %                        |
| NVFP4    | v3 + block swizzle |        4 | 2048³  | 0.166 %                        |
| MXFP4    | v1 plain loads     |        2 | 2048³  | 0.166 %                        |
| MXFP4    | v1 plain loads     |        3 | 2048³  | 0.166 %                        |
| MXFP4    | v1 plain loads     |        4 | 2048³  | 0.166 %                        |
| MXFP4    | v2 + ldmatrix      |        2 | 2048³  | 0.166 %                        |
| MXFP4    | v2 + ldmatrix      |        3 | 2048³  | 0.166 %                        |
| MXFP4    | v2 + ldmatrix      |        4 | 2048³  | 0.166 %                        |
| MXFP4    | v3 + block swizzle |        2 | 2048³  | 0.166 %                        |
| MXFP4    | v3 + block swizzle |        3 | 2048³  | 0.166 %                        |
| MXFP4    | v3 + block swizzle |        4 | 2048³  | 0.166 %                        |
