### (d) y = x @ Wᵀ, W = 360448×4096 BF16 (2.95 GB). Predicted crossover batch B* = peak / (2·BW/bytes) = 387

|   batch M (tokens) | time (measured)   |   GB/s (measured) |   TFLOPS (measured) |   tokens/s if W were the whole model | roofline prediction   | bound   |
|--------------------|-------------------|-------------------|---------------------|--------------------------------------|-----------------------|---------|
|                  1 | 15.55 ms          |               190 |                 0.2 |                                   64 | 13.61 ms              | memory  |
|                  8 | 11.70 ms          |               253 |                 2.0 |                                  684 | 13.63 ms              | memory  |
|                 32 | 12.71 ms          |               234 |                 7.4 |                                2,517 | 13.71 ms              | memory  |
|                128 | 13.81 ms          |               221 |                27.4 |                                9,268 | 14.04 ms              | memory  |
|                256 | 19.70 ms          |               159 |                38.4 |                               12,996 | 14.47 ms              | memory  |
|                512 | 18.55 ms          |               179 |                81.5 |                               27,596 | 18.00 ms              | compute |
|               1024 | 31.42 ms          |               118 |                96.2 |                               32,592 | 36.00 ms              | compute |
|               2048 | 64.91 ms          |                68 |                93.2 |                               31,554 | 71.99 ms              | compute |
