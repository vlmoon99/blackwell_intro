### (e) Training-step speed and MFU (model FLOPs = 6·N·tokens)

| gradient checkpointing   |   tokens/step | step time   | 6·N·tokens   | achieved (model FLOPs)   | MFU vs 84   |   tokens/s |
|--------------------------|---------------|-------------|--------------|--------------------------|-------------|------------|
| off                      |         16384 | 396.3 ms    | 16.50 TFLOP  | 41.6 TFLOPS              | 50%         |     41,346 |
| on                       |         16384 | 477.7 ms    | 16.50 TFLOP  | 34.5 TFLOPS              | 41%         |     34,294 |
