### (d) One AdamW step, FP32 master weights + BF16 autocast, 16384 tokens × d=1024

| gradient checkpointing   | params N   | formula 16·N   | measured static (weights+grads+Adam)   | measured extra at peak (activations, temps)   |
|--------------------------|------------|----------------|----------------------------------------|-----------------------------------------------|
| off                      | 168 M      | 2.69 GB        | 2.75 GB                                | 7.99 GB                                       |
| on                       | 168 M      | 2.69 GB        | 2.75 GB                                | 1.87 GB                                       |
