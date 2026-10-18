### Next-token distribution after each sampling rule

| prompt    | setting         |   entropy (nats) |   tokens that can be picked | top 3                                    |
|-----------|-----------------|------------------|-----------------------------|------------------------------------------|
| confident | greedy          |             0.00 |                           1 | ' Paris' 1.00, '"' 0.00, '!' 0.00        |
| confident | temperature 0.7 |             0.88 |                      151936 | ' Paris' 0.81, ' a' 0.10, ' in' 0.02     |
| confident | temperature 1.0 |             2.56 |                      151936 | ' Paris' 0.53, ' a' 0.12, ' in' 0.04     |
| confident | temperature 1.5 |             7.41 |                      151936 | ' Paris' 0.13, ' a' 0.05, ' in' 0.02     |
| confident | top-k 50        |             1.92 |                          50 | ' Paris' 0.57, ' a' 0.13, ' in' 0.04     |
| confident | top-p 0.9       |             1.77 |                          32 | ' Paris' 0.59, ' a' 0.13, ' in' 0.04     |
| confident | min-p 0.1       |             0.48 |                           2 | ' Paris' 0.82, ' a' 0.18, '!' 0.00       |
| open      | greedy          |             0.00 |                           1 | ' young' 1.00, '"' 0.00, '!' 0.00        |
| open      | temperature 0.7 |             3.01 |                      151936 | ' young' 0.34, ' king' 0.12, ' boy' 0.08 |
| open      | temperature 1.0 |             5.23 |                      151936 | ' young' 0.14, ' king' 0.06, ' boy' 0.05 |
| open      | temperature 1.5 |             8.49 |                      151936 | ' young' 0.03, ' king' 0.02, ' boy' 0.01 |
| open      | top-k 50        |             3.23 |                          50 | ' young' 0.20, ' king' 0.10, ' boy' 0.07 |
| open      | top-p 0.9       |             4.48 |                         636 | ' young' 0.15, ' king' 0.07, ' boy' 0.06 |
| open      | min-p 0.1       |             2.21 |                          12 | ' young' 0.29, ' king' 0.14, ' boy' 0.11 |
