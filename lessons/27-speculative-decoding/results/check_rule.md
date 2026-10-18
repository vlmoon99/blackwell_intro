### Rejection-sampling rule on toy distributions (200k samples, vocab 8)

| case                         |   TV(draft q, target p) |   acceptance = 1 - TV |   TV(output, p) |   TV(n samples of p, p) (noise level) |
|------------------------------|-------------------------|-----------------------|-----------------|---------------------------------------|
| 0                            |                  0.5495 |                0.4483 |          0.0022 |                                0.0021 |
| 1                            |                  0.2412 |                0.7582 |          0.0020 |                                0.0010 |
| 2                            |                  0.7939 |                0.2061 |          0.0017 |                                0.0018 |
| engine function, 20k samples |                  0.7939 |                       |          0.0040 |                                       |
