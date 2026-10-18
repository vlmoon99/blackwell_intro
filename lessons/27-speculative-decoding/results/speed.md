### Speculative decoding, Qwen/Qwen3-8B target, 256 new tokens, batch 1

| prompt     | method                      |   k |   acceptance |   tokens / target forward |   tok/s |   speed-up |   predicted (iid model) |
|------------|-----------------------------|-----|--------------|---------------------------|---------|------------|-------------------------|
| code       | plain decoding              |   0 |              |                      1.00 |   13.54 |       1.00 |                         |
| code       | draft model (0.6B), greedy  |   1 |         0.77 |                      1.77 |   18.98 |       1.40 |                    1.59 |
| code       | n-gram lookup, greedy       |   1 |         0.26 |                      1.14 |   14.98 |       1.11 |                    1.30 |
| code       | draft model, sampling t=0.8 |   1 |         0.78 |                      1.78 |   19.07 |       1.41 |                    1.61 |
| code       | draft model (0.6B), greedy  |   2 |         0.67 |                      2.35 |   23.08 |       1.70 |                    1.70 |
| code       | n-gram lookup, greedy       |   2 |         0.17 |                      1.17 |   15.45 |       1.14 |                    1.23 |
| code       | draft model, sampling t=0.8 |   2 |         0.65 |                      2.29 |   22.44 |       1.66 |                    1.65 |
| code       | draft model (0.6B), greedy  |   3 |         0.61 |                      2.84 |   25.81 |       1.91 |                    1.59 |
| code       | n-gram lookup, greedy       |   3 |         0.12 |                      1.18 |   15.50 |       1.14 |                    1.16 |
| code       | draft model, sampling t=0.8 |   3 |         0.61 |                      2.81 |   25.24 |       1.86 |                    1.57 |
| code       | draft model (0.6B), greedy  |   4 |         0.56 |                      3.24 |   27.21 |       2.01 |                    1.40 |
| code       | n-gram lookup, greedy       |   4 |         0.09 |                      1.19 |   15.55 |       1.15 |                    1.13 |
| code       | draft model, sampling t=0.8 |   4 |         0.55 |                      3.16 |   26.21 |       1.94 |                    1.36 |
| code       | draft model (0.6B), greedy  |   6 |         0.43 |                      3.56 |   25.91 |       1.91 |                    0.95 |
| code       | n-gram lookup, greedy       |   6 |         0.07 |                      1.20 |   15.75 |       1.16 |                    1.10 |
| code       | draft model, sampling t=0.8 |   6 |         0.56 |                      4.34 |   30.70 |       2.27 |                    1.23 |
| code       | draft model (0.6B), greedy  |   8 |         0.42 |                      4.34 |   27.46 |       2.03 |                    0.82 |
| code       | n-gram lookup, greedy       |   8 |         0.05 |                      1.20 |   15.73 |       1.16 |                    1.07 |
| code       | draft model, sampling t=0.8 |   8 |         0.44 |                      4.41 |   27.39 |       2.02 |                    0.84 |
| prose      | plain decoding              |   0 |              |                      1.00 |   13.59 |       1.00 |                         |
| prose      | draft model (0.6B), greedy  |   1 |         0.50 |                      1.50 |   16.63 |       1.22 |                    1.35 |
| prose      | n-gram lookup, greedy       |   1 |         0.09 |                      1.03 |   13.52 |       0.99 |                    1.13 |
| prose      | draft model, sampling t=0.8 |   1 |         0.57 |                      1.56 |   17.17 |       1.26 |                    1.41 |
| prose      | draft model (0.6B), greedy  |   2 |         0.38 |                      1.77 |   17.98 |       1.32 |                    1.22 |
| prose      | n-gram lookup, greedy       |   2 |         0.05 |                      1.03 |   13.52 |       0.99 |                    1.08 |
| prose      | draft model, sampling t=0.8 |   2 |         0.48 |                      1.97 |   19.99 |       1.47 |                    1.37 |
| prose      | draft model (0.6B), greedy  |   3 |         0.39 |                      2.17 |   20.23 |       1.49 |                    1.14 |
| prose      | n-gram lookup, greedy       |   3 |         0.02 |                      1.02 |   13.41 |       0.99 |                    1.04 |
| prose      | draft model, sampling t=0.8 |   3 |         0.37 |                      2.12 |   19.61 |       1.44 |                    1.12 |
| prose      | draft model (0.6B), greedy  |   4 |         0.31 |                      2.25 |   19.11 |       1.41 |                    0.94 |
| prose      | n-gram lookup, greedy       |   4 |         0.01 |                      1.02 |   13.42 |       0.99 |                    1.04 |
| prose      | draft model, sampling t=0.8 |   4 |         0.29 |                      2.15 |   18.50 |       1.36 |                    0.91 |
| prose      | draft model (0.6B), greedy  |   6 |         0.23 |                      2.37 |   17.39 |       1.28 |                    0.71 |
| prose      | n-gram lookup, greedy       |   6 |         0.01 |                      1.02 |   13.40 |       0.99 |                    1.03 |
| prose      | draft model, sampling t=0.8 |   6 |         0.19 |                      2.12 |   15.42 |       1.13 |                    0.67 |
| prose      | draft model (0.6B), greedy  |   8 |         0.17 |                      2.39 |   15.39 |       1.13 |                    0.58 |
| prose      | n-gram lookup, greedy       |   8 |         0.01 |                      1.03 |   13.43 |       0.99 |                    1.03 |
| prose      | draft model, sampling t=0.8 |   8 |         0.18 |                      2.42 |   15.43 |       1.14 |                    0.58 |
| repetitive | plain decoding              |   0 |              |                      1.00 |   13.51 |       1.00 |                         |
| repetitive | draft model (0.6B), greedy  |   1 |         0.80 |                      1.80 |   19.11 |       1.41 |                    1.62 |
| repetitive | n-gram lookup, greedy       |   1 |         0.44 |                      1.25 |   16.44 |       1.22 |                    1.49 |
| repetitive | draft model, sampling t=0.8 |   1 |         0.82 |                      1.82 |   19.19 |       1.42 |                    1.64 |
| repetitive | draft model (0.6B), greedy  |   2 |         0.72 |                      2.44 |   23.54 |       1.74 |                    1.79 |
| repetitive | n-gram lookup, greedy       |   2 |         0.34 |                      1.36 |   17.77 |       1.32 |                    1.50 |
| repetitive | draft model, sampling t=0.8 |   2 |         0.72 |                      2.44 |   23.61 |       1.75 |                    1.79 |
| repetitive | draft model (0.6B), greedy  |   3 |         0.63 |                      2.88 |   25.47 |       1.89 |                    1.62 |
| repetitive | n-gram lookup, greedy       |   3 |         0.27 |                      1.41 |   18.32 |       1.36 |                    1.39 |
| repetitive | draft model, sampling t=0.8 |   3 |         0.70 |                      3.08 |   27.25 |       2.02 |                    1.82 |
| repetitive | draft model (0.6B), greedy  |   4 |         0.58 |                      3.32 |   26.88 |       1.99 |                    1.46 |
| repetitive | n-gram lookup, greedy       |   4 |         0.20 |                      1.41 |   18.30 |       1.35 |                    1.28 |
| repetitive | draft model, sampling t=0.8 |   4 |         0.56 |                      3.20 |   26.08 |       1.93 |                    1.39 |
| repetitive | draft model (0.6B), greedy  |   6 |         0.49 |                      3.88 |   27.51 |       2.04 |                    1.06 |
| repetitive | n-gram lookup, greedy       |   6 |         0.17 |                      1.47 |   19.11 |       1.41 |                    1.22 |
| repetitive | draft model, sampling t=0.8 |   6 |         0.74 |                      5.33 |   35.22 |       2.61 |                    1.85 |
| repetitive | draft model (0.6B), greedy  |   8 |         0.37 |                      3.94 |   24.02 |       1.78 |                    0.75 |
| repetitive | n-gram lookup, greedy       |   8 |         0.14 |                      1.54 |   20.02 |       1.48 |                    1.18 |
| repetitive | draft model, sampling t=0.8 |   8 |         0.32 |                      3.56 |   21.83 |       1.62 |                    0.70 |
