### (e) Training-step speed and MFU (model FLOPs = 6·N·tokens)

| gradient checkpointing   |   tokens/step | step time   | 6·N·tokens   | achieved (model FLOPs)   | MFU vs 84   |   tokens/s |
|--------------------------|---------------|-------------|--------------|--------------------------|-------------|------------|
| off                      |         16384 | 561.3 ms    | 16.50 TFLOP  | 29.4 TFLOPS              | 35%         |     29,189 |
| on                       |         16384 | 670.0 ms    | 16.50 TFLOP  | 24.6 TFLOPS              | 29%         |     24,455 |
