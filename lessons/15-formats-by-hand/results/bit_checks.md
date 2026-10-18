### 1. Our formats vs PyTorch's casts

| check                                                  |   values | identical   |
|--------------------------------------------------------|----------|-------------|
| FP8 E4M3: our bit patterns vs torch .to(float8_e4m3fn) |  1048576 | 100.0000%   |
| FP8 E5M2: our bit patterns vs torch .to(float8_e5m2)   |  1048576 | 100.0000%   |
| NVFP4 block scales vs common/formats.py                |    65536 | 100.0000%   |
| NVFP4 packed bytes vs common/formats.py                |   524288 | 100.0000%   |
