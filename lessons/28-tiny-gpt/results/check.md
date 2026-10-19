### Correctness checks

| check                                                             | value                                                | ok   |
|-------------------------------------------------------------------|------------------------------------------------------|------|
| loss at init vs ln(256) = 5.545                                   | 5.638                                                | True |
| causal: max change before the edited token (must be 0)            | 0.00e+00                                             | True |
| ... and after it (must be > 0)                                    | 1.07e+00                                             | True |
| RoPE: score(10,3) - score(50,43), same distance                   | 2.86e-06                                             | True |
| overfit one batch of random bytes, 150 steps, lr 1e-3 (loss → ~0) | 0.001                                                | True |
| torch.compile vs eager, max logit diff (BF16)                     | 7.81e-03                                             | True |
| parameters (non-embedding) per size                               | tiny 3.2 M, small 19.1 M, base 56.8 M, large 152.1 M | True |
