### (a) Teacher vs noisy student: 512 positions × 32000-token vocab

|   logit noise σ |   mean KL(p‖q) nats |   mean KL(q‖p) |   p99 token KL |   max token KL | top-1 agreement   |   perplexity | Δ perplexity   |
|-----------------|---------------------|----------------|----------------|----------------|-------------------|--------------|----------------|
|            0    |              0      |         0      |          0     |          0     | 100.0%            |        5.065 | +0.00%         |
|            0.05 |              0.0007 |         0.0007 |          0.004 |          0.006 | 99.0%             |        5.066 | +0.04%         |
|            0.1  |              0.0027 |         0.0027 |          0.011 |          0.024 | 97.5%             |        5.077 | +0.25%         |
|            0.2  |              0.0105 |         0.0107 |          0.06  |          0.083 | 93.0%             |        5.145 | +1.59%         |
|            0.5  |              0.0606 |         0.0611 |          0.271 |          0.316 | 87.5%             |        5.314 | +4.93%         |
|            1    |              0.2332 |         0.2324 |          0.975 |          2.05  | 76.0%             |        6.427 | +26.90%        |
|            2    |              1.0137 |         1.1131 |          3.397 |          4.009 | 56.2%             |       14.519 | +186.68%       |

Teacher entropy: mean 1.634 nats = 2.357 bits per token. Teacher perplexity on its own samples: 5.065.

### (b1) How often each FP4 magnitude is used (NVFP4 on a normal 4096×4096 weight)

|   FP4 magnitude | share of weights   |
|-----------------|--------------------|
|             0   | 6.8%               |
|             0.5 | 13.4%              |
|             1   | 12.7%              |
|             1.5 | 11.7%              |
|             2   | 15.1%              |
|             3   | 15.3%              |
|             4   | 13.8%              |
|             6   | 11.2%              |

### (b2) Information actually carried by 4-bit codes

| quantizer                  |   bits stored per code |   entropy of codes (bits) | unused capacity   |
|----------------------------|------------------------|---------------------------|-------------------|
| NVFP4 (scale per 16)       |                      4 |                      3.97 | 1%                |
| INT4, one scale per tensor |                      4 |                      2.44 | 39%               |

Entropy is the lower bound on bits/code for a lossless entropy coder. Scale bits (NVFP4: +0.5 bit/value) are not counted here.
