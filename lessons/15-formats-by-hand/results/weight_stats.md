### 4. What real weights look like

| tensor                   | shape      | std    |   max / std |   kurtosis |   input channels > 5x median max |
|--------------------------|------------|--------|-------------|------------|----------------------------------|
| L0.q_proj                | 4096x4096  | 0.0260 |        21.2 |        3.9 |                                0 |
| L0.down_proj             | 4096x12288 | 0.0265 |        32.4 |        4.3 |                               32 |
| L18.q_proj               | 4096x4096  | 0.0254 |        16.5 |        4.7 |                                0 |
| L18.down_proj            | 4096x12288 | 0.0264 |        45.9 |        4.2 |                               23 |
| Gaussian, same shape/std | 4096x4096  | 0.0254 |         5.4 |        3.0 |                                0 |
