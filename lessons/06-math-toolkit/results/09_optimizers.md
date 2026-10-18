### (a) Ill-conditioned least squares (cond ~1084), batch 256, start loss 7213, target = within 0.72 of the optimum

| optimizer        | lr                    | steps to target     | final gap   |
|------------------|-----------------------|---------------------|-------------|
| SGD              | 0.00024 (= 0.25/λmax) | 4150                | 7.17e-01    |
| SGD              | 0.00049 (= 0.50/λmax) | 2080                | 7.16e-01    |
| SGD              | 0.00098 (= 1.00/λmax) | 1060                | 6.90e-01    |
| SGD              | 0.0019 (= 1.90/λmax)  | 570                 | 7.04e-01    |
| SGD              | 0.0024 (= 2.50/λmax)  | not reached (20000) | diverged    |
| SGD+momentum 0.9 | 9.8e-05 (= 0.10/λmax) | 1030                | 7.13e-01    |
| SGD+momentum 0.9 | 0.00049 (= 0.50/λmax) | 230                 | 6.13e-01    |
| SGD+momentum 0.9 | 0.00098 (= 1.00/λmax) | 160                 | 6.62e-01    |
| SGD+momentum 0.9 | 0.002 (= 2.00/λmax)   | not reached (20000) | diverged    |
| SGD+momentum 0.9 | 0.0029 (= 3.00/λmax)  | not reached (20000) | diverged    |
| AdamW            | 0.003 (no λ link)     | 1850                | 7.19e-01    |
| AdamW            | 0.01 (no λ link)      | 590                 | 6.79e-01    |
| AdamW            | 0.03 (no λ link)      | 190                 | 4.92e-01    |
| AdamW            | 0.1 (no λ link)       | 90                  | 4.79e-01    |
