### Video generation, napkin estimate (not measured)

| model                        |   latent tokens |   TFLOP per step (linear) |   TFLOP per step (attention) |   attention share |   PFLOP total (50 steps, CFG) |   minutes at peak |   minutes at 60% of peak |
|------------------------------|-----------------|---------------------------|------------------------------|-------------------|-------------------------------|-------------------|--------------------------|
| Wan2.1 1.3B, 480p, 81 frames |           32760 |                     85.18 |                       197.82 |              0.70 |                         28.30 |              4.84 |                     8.07 |
| Wan2.1 14B, 720p, 81 frames  |           75600 |                   2116.80 |                      4682.02 |              0.69 |                        679.88 |            116.27 |                   193.78 |
