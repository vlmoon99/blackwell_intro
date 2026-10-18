### (d) y = x @ Wᵀ, W = 360448×4096 BF16 (2.95 GB). Predicted crossover batch B* = peak / (2·BW/bytes) = 387

|   batch M (tokens) | time (measured)   |   GB/s (measured) |   TFLOPS (measured) |   tokens/s if W were the whole model | roofline prediction   | bound   |
|--------------------|-------------------|-------------------|---------------------|--------------------------------------|-----------------------|---------|
|                  1 | 29.35 ms          |               101 |                 0.1 |                                   34 | 13.61 ms              | memory  |
|                  8 | 21.75 ms          |               136 |                 1.1 |                                  368 | 13.63 ms              | memory  |
|                 32 | 27.00 ms          |               110 |                 3.5 |                                1,185 | 13.71 ms              | memory  |
|                128 | 29.18 ms          |               104 |                13.0 |                                4,386 | 14.04 ms              | memory  |
|                256 | 41.43 ms          |                76 |                18.2 |                                6,179 | 14.47 ms              | memory  |
|                512 | 38.61 ms          |                86 |                39.2 |                               13,261 | 18.00 ms              | compute |
|               1024 | 200.13 ms         |                18 |                15.1 |                                5,117 | 36.00 ms              | compute |
|               2048 | 125.42 ms         |                35 |                48.2 |                               16,330 | 71.99 ms              | compute |
