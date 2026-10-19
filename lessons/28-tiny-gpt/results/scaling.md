### Same tokens, different sizes

| model          |   params M (non-embedding) |   tokens seen M |   final val loss |   bits per byte |   train minutes |
|----------------|----------------------------|-----------------|------------------|-----------------|-----------------|
| tiny           |                      3.230 |          24.576 |            0.710 |           1.025 |           0.658 |
| small          |                     19.110 |          24.576 |            0.604 |           0.872 |           4.220 |
| base           |                     56.833 |          24.576 |            0.566 |           0.816 |           4.594 |
| base, main run |                     56.833 |          65.536 |            0.499 |           0.720 |          12.675 |
