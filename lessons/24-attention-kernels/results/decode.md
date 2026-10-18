### Decode, one new token per sequence vs its KV cache (one layer)

| method                         |   batch |   context |       µs |   KV read GB/s |   KV MB |
|--------------------------------|---------|-----------|----------|----------------|---------|
| naive (PyTorch)                |       1 |      1024 |    363.5 |           11.5 |     4.2 |
| SDPA (PyTorch)                 |       1 |      1024 |     16.3 |          258.0 |     4.2 |
| ours, 1 split                  |       1 |      1024 |     29.8 |          140.5 |     4.2 |
| ours, split-K (flash decoding) |       1 |      1024 |     31.2 |          134.6 |     4.2 |
| ours, paged (16-token pages)   |       1 |      1024 |     31.2 |          134.5 |     4.2 |
| naive (PyTorch)                |       1 |      4096 |   1829.7 |            9.2 |    16.8 |
| SDPA (PyTorch)                 |       1 |      4096 |     26.7 |          627.7 |    16.8 |
| ours, 1 split                  |       1 |      4096 |     98.0 |          171.1 |    16.8 |
| ours, split-K (flash decoding) |       1 |      4096 |     32.2 |          520.5 |    16.8 |
| ours, paged (16-token pages)   |       1 |      4096 |     32.3 |          520.2 |    16.8 |
| naive (PyTorch)                |       1 |     16384 |   7471.0 |            9.0 |    67.1 |
| SDPA (PyTorch)                 |       1 |     16384 |    282.3 |          237.7 |    67.1 |
| ours, 1 split                  |       1 |     16384 |    494.6 |          135.7 |    67.1 |
| ours, split-K (flash decoding) |       1 |     16384 |    277.6 |          241.8 |    67.1 |
| ours, paged (16-token pages)   |       1 |     16384 |    289.0 |          232.2 |    67.1 |
| naive (PyTorch)                |       1 |     32768 |  15485.6 |            8.7 |   134.2 |
| SDPA (PyTorch)                 |       1 |     32768 |    565.0 |          237.6 |   134.2 |
| ours, 1 split                  |       1 |     32768 |    974.4 |          137.7 |   134.2 |
| ours, split-K (flash decoding) |       1 |     32768 |    559.0 |          240.1 |   134.2 |
| ours, paged (16-token pages)   |       1 |     32768 |    560.5 |          239.5 |   134.2 |
| naive (PyTorch)                |       4 |      1024 |   1876.3 |            8.9 |    16.8 |
| SDPA (PyTorch)                 |       4 |      1024 |     24.6 |          680.7 |    16.8 |
| ours, 1 split                  |       4 |      1024 |     34.2 |          490.2 |    16.8 |
| ours, split-K (flash decoding) |       4 |      1024 |     31.3 |          536.2 |    16.8 |
| ours, paged (16-token pages)   |       4 |      1024 |     32.0 |          524.5 |    16.8 |
| naive (PyTorch)                |       4 |      4096 |   7438.4 |            9.0 |    67.1 |
| SDPA (PyTorch)                 |       4 |      4096 |    281.7 |          238.2 |    67.1 |
| ours, 1 split                  |       4 |      4096 |    302.8 |          221.6 |    67.1 |
| ours, split-K (flash decoding) |       4 |      4096 |    287.1 |          233.8 |    67.1 |
| ours, paged (16-token pages)   |       4 |      4096 |    290.2 |          231.2 |    67.1 |
| naive (PyTorch)                |       4 |     16384 |  30508.3 |            8.8 |   268.4 |
| SDPA (PyTorch)                 |       4 |     16384 |   1091.4 |          245.9 |   268.4 |
| ours, 1 split                  |       4 |     16384 |   1109.6 |          241.9 |   268.4 |
| ours, split-K (flash decoding) |       4 |     16384 |   1109.6 |          241.9 |   268.4 |
| ours, paged (16-token pages)   |       4 |     16384 |   1098.6 |          244.3 |   268.4 |
| naive (PyTorch)                |       4 |     32768 |  62006.7 |            8.7 |   536.9 |
| SDPA (PyTorch)                 |       4 |     32768 |   2127.0 |          252.4 |   536.9 |
| ours, 1 split                  |       4 |     32768 |   2228.7 |          240.9 |   536.9 |
| ours, split-K (flash decoding) |       4 |     32768 |   2196.0 |          244.5 |   536.9 |
| ours, paged (16-token pages)   |       4 |     32768 |   2210.7 |          242.8 |   536.9 |
| naive (PyTorch)                |      16 |      1024 |   7828.4 |            8.6 |    67.1 |
| SDPA (PyTorch)                 |      16 |      1024 |    290.3 |          231.2 |    67.1 |
| ours, 1 split                  |      16 |      1024 |    289.6 |          231.7 |    67.1 |
| ours, split-K (flash decoding) |      16 |      1024 |    286.2 |          234.5 |    67.1 |
| ours, paged (16-token pages)   |      16 |      1024 |    299.7 |          223.9 |    67.1 |
| naive (PyTorch)                |      16 |      4096 |  30098.2 |            8.9 |   268.4 |
| SDPA (PyTorch)                 |      16 |      4096 |   1109.8 |          241.9 |   268.4 |
| ours, 1 split                  |      16 |      4096 |   1117.2 |          240.3 |   268.4 |
| ours, split-K (flash decoding) |      16 |      4096 |   1111.1 |          241.6 |   268.4 |
| ours, paged (16-token pages)   |      16 |      4096 |   1110.0 |          241.8 |   268.4 |
| naive (PyTorch)                |      16 |     16384 | 121141.1 |            8.9 |  1073.7 |
| SDPA (PyTorch)                 |      16 |     16384 |   4385.3 |          244.8 |  1073.7 |
| ours, 1 split                  |      16 |     16384 |   4416.4 |          243.1 |  1073.7 |
| ours, split-K (flash decoding) |      16 |     16384 |   4374.7 |          245.4 |  1073.7 |
| ours, paged (16-token pages)   |      16 |     16384 |   4418.6 |          243.0 |  1073.7 |
| naive (PyTorch)                |      16 |     32768 | 257690.8 |            8.3 |  2147.5 |
| SDPA (PyTorch)                 |      16 |     32768 |   8709.2 |          246.6 |  2147.5 |
| ours, 1 split                  |      16 |     32768 |   8840.3 |          242.9 |  2147.5 |
| ours, split-K (flash decoding) |      16 |     32768 |   8799.8 |          244.0 |  2147.5 |
| ours, paged (16-token pages)   |      16 |     32768 |   8894.9 |          241.4 |  2147.5 |
