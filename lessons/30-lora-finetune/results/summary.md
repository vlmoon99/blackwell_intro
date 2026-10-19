### Qwen3-8B + LoRA on BANKING77: task gain vs general cost

| metric                                | base       | after LoRA                                                 |
|---------------------------------------|------------|------------------------------------------------------------|
| BANKING77 accuracy (3,076 test msgs)  | 62.4 ± 1.7 | 89.7 ± 1.1                                                 |
| answer is a valid intent name         | 97.1%      | 100.0%                                                     |
| KL vs base on wikitext (nats)         | 0 (ref)    | 0.0371                                                     |
| top-1 agreement with base on wikitext | 100%       | 93.9%                                                      |
| perplexity, wikitext                  | 10.192     | 9.203                                                      |
| GSM8K accuracy                        | 94.0       | 93.8 (paired -0.2 ± 1.8)                                   |
| MMLU accuracy                         | 71.1       | 75.0 (paired +3.9 ± 2.0)                                   |
| training                              | -          | 3000 msgs, 46 min, 471 tok/s, peak 25.6 GB, 44 M trainable |
