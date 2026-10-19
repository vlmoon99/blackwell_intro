### Program order: row-major vs grouped, 128x128x64 tiles

| order                 |   TFLOPS @ 8192^3 |
|-----------------------|-------------------|
| row-major (GROUP_M=1) |              31.1 |
| grouped (GROUP_M=8)   |              88.5 |
