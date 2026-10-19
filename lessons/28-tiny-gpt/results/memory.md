### Training memory: textbook budget vs measured peak

| setup                           |   params M |   weights+grads+Adam GB (16 B/param) | activations GB (34·s·b·d·L)   | formula total GB   |   measured peak GB |
|---------------------------------|------------|--------------------------------------|-------------------------------|--------------------|--------------------|
| FP32, eager · base              |      57.03 |                                 0.91 | -                             | -                  |               5.50 |
| BF16 autocast, eager · base     |      57.03 |                                 0.91 | 1.711276032                   | 2.623746048        |               3.83 |
| BF16, torch.compile · base      |      57.03 |                                 0.91 | 1.711276032                   | 2.623746048        |               3.08 |
| BF16, compile, batch 64 · base  |      57.03 |                                 0.91 | 6.845104128                   | 7.757574144        |               9.68 |
| BF16, compile, batch 32 · large |     152.33 |                                 2.44 | 6.845104128                   | 9.282404352        |              10.93 |
