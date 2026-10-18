### 2. One scheduler setting: CUTLASS NVFP4 at 8192³ vs tile swizzle

|   swizzle | size   |   CUTLASS NVFP4 TFLOPS |
|-----------|--------|------------------------|
|         0 | 8192³  |                   96.4 |
|         1 | 8192³  |                   90.8 |
|         2 | 8192³  |                  161.0 |
|         4 | 8192³  |                  267.3 |
|         8 | 8192³  |                  352.1 |
|        16 | 8192³  |                  356.8 |
