### Softmax three ways (100,000 values, scale 8)

| method                              | max abs error vs FP64            |
|-------------------------------------|----------------------------------|
| textbook exp(x) / Σ exp(x), FP32    | 4.08e-07                         |
| two-pass (subtract max first), FP32 | 4.08e-07                         |
| online, chunks of 1,000, FP32       | 6.17e-07                         |
| online, chunks of 64, FP32          | 1.11e-06                         |
| textbook on [1000, 999, 0], FP32    | tensor([nan, nan, 0.])           |
| online on [1000, 999, 0], FP32      | tensor([0.7311, 0.2689, 0.0000]) |
