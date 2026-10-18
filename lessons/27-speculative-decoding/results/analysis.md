### Cost model check: alpha implied by tokens per forward, c = 0.14, v from costs.md

| prompt     | method                      |   k |   accepted / drafted |   implied per-position alpha |   tokens / target forward |   cost-model speed-up |   measured speed-up |   measured / model |
|------------|-----------------------------|-----|----------------------|------------------------------|---------------------------|-----------------------|---------------------|--------------------|
| code       | draft model, greedy         |   1 |                 0.77 |                         0.77 |                      1.77 |                  1.59 |                1.40 |               0.88 |
| code       | draft model, sampling t=0.8 |   1 |                 0.78 |                         0.78 |                      1.78 |                  1.60 |                1.41 |               0.88 |
| code       | draft model, greedy         |   2 |                 0.67 |                         0.76 |                      2.35 |                  1.87 |                1.70 |               0.91 |
| code       | draft model, sampling t=0.8 |   2 |                 0.65 |                         0.74 |                      2.29 |                  1.82 |                1.66 |               0.91 |
| code       | draft model, greedy         |   3 |                 0.61 |                         0.78 |                      2.84 |                  2.03 |                1.91 |               0.94 |
| code       | draft model, sampling t=0.8 |   3 |                 0.61 |                         0.77 |                      2.81 |                  2.01 |                1.86 |               0.93 |
| code       | draft model, greedy         |   4 |                 0.56 |                         0.78 |                      3.24 |                  2.10 |                2.01 |               0.95 |
| code       | draft model, sampling t=0.8 |   4 |                 0.55 |                         0.77 |                      3.16 |                  2.05 |                1.94 |               0.94 |
| code       | draft model, greedy         |   6 |                 0.43 |                         0.76 |                      3.56 |                  1.95 |                1.91 |               0.98 |
| code       | draft model, sampling t=0.8 |   6 |                 0.56 |                         0.83 |                      4.34 |                  2.38 |                2.27 |               0.95 |
| code       | draft model, greedy         |   8 |                 0.42 |                         0.80 |                      4.34 |                  2.06 |                2.03 |               0.98 |
| code       | draft model, sampling t=0.8 |   8 |                 0.44 |                         0.81 |                      4.41 |                  2.10 |                2.02 |               0.96 |
| prose      | draft model, greedy         |   1 |                 0.50 |                         0.50 |                      1.50 |                  1.35 |                1.22 |               0.91 |
| prose      | draft model, sampling t=0.8 |   1 |                 0.57 |                         0.56 |                      1.56 |                  1.41 |                1.26 |               0.90 |
| prose      | draft model, greedy         |   2 |                 0.38 |                         0.51 |                      1.77 |                  1.41 |                1.32 |               0.94 |
| prose      | draft model, sampling t=0.8 |   2 |                 0.48 |                         0.60 |                      1.97 |                  1.57 |                1.47 |               0.94 |
| prose      | draft model, greedy         |   3 |                 0.39 |                         0.60 |                      2.17 |                  1.55 |                1.49 |               0.96 |
| prose      | draft model, sampling t=0.8 |   3 |                 0.37 |                         0.58 |                      2.12 |                  1.51 |                1.44 |               0.95 |
| prose      | draft model, greedy         |   4 |                 0.31 |                         0.59 |                      2.25 |                  1.46 |                1.41 |               0.96 |
| prose      | draft model, sampling t=0.8 |   4 |                 0.29 |                         0.56 |                      2.15 |                  1.40 |                1.36 |               0.97 |
| prose      | draft model, greedy         |   6 |                 0.23 |                         0.59 |                      2.37 |                  1.30 |                1.28 |               0.98 |
| prose      | draft model, sampling t=0.8 |   6 |                 0.19 |                         0.53 |                      2.12 |                  1.16 |                1.13 |               0.98 |
| prose      | draft model, greedy         |   8 |                 0.17 |                         0.59 |                      2.39 |                  1.14 |                1.13 |               1.00 |
| prose      | draft model, sampling t=0.8 |   8 |                 0.18 |                         0.59 |                      2.42 |                  1.15 |                1.14 |               0.99 |
| repetitive | draft model, greedy         |   1 |                 0.80 |                         0.80 |                      1.80 |                  1.62 |                1.41 |               0.87 |
| repetitive | draft model, sampling t=0.8 |   1 |                 0.82 |                         0.82 |                      1.82 |                  1.63 |                1.42 |               0.87 |
| repetitive | draft model, greedy         |   2 |                 0.72 |                         0.80 |                      2.44 |                  1.94 |                1.74 |               0.90 |
| repetitive | draft model, sampling t=0.8 |   2 |                 0.72 |                         0.80 |                      2.44 |                  1.94 |                1.75 |               0.90 |
| repetitive | draft model, greedy         |   3 |                 0.63 |                         0.78 |                      2.88 |                  2.06 |                1.89 |               0.92 |
| repetitive | draft model, sampling t=0.8 |   3 |                 0.70 |                         0.83 |                      3.08 |                  2.21 |                2.02 |               0.91 |
| repetitive | draft model, greedy         |   4 |                 0.58 |                         0.79 |                      3.32 |                  2.16 |                1.99 |               0.92 |
| repetitive | draft model, sampling t=0.8 |   4 |                 0.56 |                         0.77 |                      3.20 |                  2.08 |                1.93 |               0.93 |
| repetitive | draft model, greedy         |   6 |                 0.49 |                         0.79 |                      3.88 |                  2.13 |                2.04 |               0.96 |
| repetitive | draft model, sampling t=0.8 |   6 |                 0.74 |                         0.91 |                      5.33 |                  2.93 |                2.61 |               0.89 |
| repetitive | draft model, greedy         |   8 |                 0.37 |                         0.77 |                      3.94 |                  1.87 |                1.78 |               0.95 |
| repetitive | draft model, sampling t=0.8 |   8 |                 0.32 |                         0.74 |                      3.56 |                  1.69 |                1.62 |               0.96 |
