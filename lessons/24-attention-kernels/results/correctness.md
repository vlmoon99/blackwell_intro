### Every kernel vs an FP32 reference (random BF16 inputs, Qwen3-8B head shapes)

| kernel                                               | case                                                   |   max abs error |
|------------------------------------------------------|--------------------------------------------------------|-----------------|
| naive (PyTorch, BF16 in, FP32 maths)                 | prefill B=1 T=64                                       |        7.72e-03 |
| SDPA (PyTorch, BF16)                                 | prefill B=1 T=64                                       |        9.64e-03 |
| flash_prefill (ours, Triton)                         | prefill B=1 T=64                                       |        9.64e-03 |
| naive (PyTorch, BF16 in, FP32 maths)                 | prefill B=2 T=300                                      |        7.80e-03 |
| SDPA (PyTorch, BF16)                                 | prefill B=2 T=300                                      |        8.38e-03 |
| flash_prefill (ours, Triton)                         | prefill B=2 T=300                                      |        8.38e-03 |
| naive (PyTorch, BF16 in, FP32 maths)                 | prefill B=1 T=1000                                     |        7.81e-03 |
| SDPA (PyTorch, BF16)                                 | prefill B=1 T=1000                                     |        8.84e-03 |
| flash_prefill (ours, Triton)                         | prefill B=1 T=1000                                     |        8.84e-03 |
| flash_decode, contiguous cache, 1 split              | decode B=1 ctx≤1000 (lengths [1000])                   |        5.77e-04 |
| flash_decode, contiguous cache, auto splits          | decode B=1 ctx≤1000 (lengths [1000])                   |        5.45e-04 |
| flash_decode, paged cache (16-token pages, shuffled) | decode B=1 ctx≤1000 (lengths [1000])                   |        5.45e-04 |
| flash_decode, contiguous cache, 1 split              | decode B=4 ctx≤3000 (lengths [3000, 1013, 1702, 1504]) |        5.58e-04 |
| flash_decode, contiguous cache, auto splits          | decode B=4 ctx≤3000 (lengths [3000, 1013, 1702, 1504]) |        5.58e-04 |
| flash_decode, paged cache (16-token pages, shuffled) | decode B=4 ctx≤3000 (lengths [3000, 1013, 1702, 1504]) |        5.58e-04 |
| flash_decode, contiguous cache, 1 split              | decode B=3 ctx≤5001 (lengths [5001, 1897, 2088])       |        4.50e-04 |
| flash_decode, contiguous cache, auto splits          | decode B=3 ctx≤5001 (lengths [5001, 1897, 2088])       |        5.31e-04 |
| flash_decode, paged cache (16-token pages, shuffled) | decode B=3 ctx≤5001 (lengths [5001, 1897, 2088])       |        5.31e-04 |
