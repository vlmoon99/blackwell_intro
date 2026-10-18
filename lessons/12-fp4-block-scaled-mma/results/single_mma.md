### 1. One instruction, one warp: hardware vs reference

| format   | instruction                           | max |hw - reference|   | max |reference|   |
|----------|---------------------------------------|------------------------|-------------------|
| NVFP4    | m16n8k64 kind::mxf4nvf4 scale_vec::4X | 0 (exact)              | 1.18e+07 abs      |
| MXFP4    | m16n8k64 kind::mxf4nvf4 scale_vec::2X | 0 (exact)              | 20.6 abs          |
