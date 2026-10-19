### Rounding error per layer, plain vs weighted by E[x^2] of the inputs

| checkpoint                      |   plain rel. error (mean) |   E[x²]-weighted rel. error (mean) |   weighted (max) | layer with max               |
|---------------------------------|---------------------------|------------------------------------|------------------|------------------------------|
| models/qwen3-8b-nvfp4a16        |                    0.0090 |                             0.0088 |           0.0180 | model.layers.4.mlp.up_proj   |
| models/qwen3-8b-own-imatrix-a16 |                    0.0091 |                             0.0096 |           0.0829 | model.layers.1.mlp.gate_proj |
