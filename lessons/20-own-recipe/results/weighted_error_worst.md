### Layers where models/qwen3-8b-own-imatrix-a16 is worst relative to models/qwen3-8b-nvfp4a16

| layer                            |   models/qwen3-8b-nvfp4a16 plain |   models/qwen3-8b-own-imatrix-a16 plain |   models/qwen3-8b-nvfp4a16 weighted |   models/qwen3-8b-own-imatrix-a16 weighted |
|----------------------------------|----------------------------------|-----------------------------------------|-------------------------------------|--------------------------------------------|
| model.layers.1.mlp.gate_proj     |                           0.0089 |                                  0.0117 |                              0.0025 |                                     0.0829 |
| model.layers.2.mlp.gate_proj     |                           0.0089 |                                  0.0101 |                              0.0013 |                                     0.0377 |
| model.layers.3.mlp.gate_proj     |                           0.0090 |                                  0.0103 |                              0.0025 |                                     0.0384 |
| model.layers.4.mlp.gate_proj     |                           0.0090 |                                  0.0102 |                              0.0041 |                                     0.0288 |
| model.layers.5.mlp.gate_proj     |                           0.0090 |                                  0.0092 |                              0.0024 |                                     0.0084 |
| model.layers.1.self_attn.k_proj  |                           0.0090 |                                  0.0093 |                              0.0057 |                                     0.0185 |
| model.layers.1.self_attn.q_proj  |                           0.0090 |                                  0.0092 |                              0.0063 |                                     0.0154 |
| model.layers.21.self_attn.k_proj |                           0.0089 |                                  0.0095 |                              0.0072 |                                     0.0171 |
| model.layers.2.mlp.up_proj       |                           0.0089 |                                  0.0105 |                              0.0011 |                                     0.0025 |
| model.layers.7.self_attn.q_proj  |                           0.0090 |                                  0.0094 |                              0.0075 |                                     0.0159 |
| model.layers.12.self_attn.q_proj |                           0.0089 |                                  0.0092 |                              0.0073 |                                     0.0148 |
| model.layers.11.self_attn.k_proj |                           0.0089 |                                  0.0091 |                              0.0082 |                                     0.0162 |
