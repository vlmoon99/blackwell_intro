### (e) Compute-bound jobs (computed, MFU 50% ASSUMED, peaks measured in lesson 04)

| job                                                        | format   | FLOPs      | time at 50% MFU   |
|------------------------------------------------------------|----------|------------|-------------------|
| TTFT, Qwen3-8B, 4k-token prompt                            | BF16     | 6.71×10^13 | 1.60 s            |
| TTFT, Qwen3-8B, 4k-token prompt                            | NVFP4    | 6.71×10^13 | 0.45 s            |
| TTFT, Qwen3-30B-A3B, 4k-token prompt                       | NVFP4    | 2.75×10^13 | 0.19 s            |
| Pre-train 0.6B from scratch, Chinchilla 12B tokens (6·N·D) | BF16     | 4.32×10^19 | 11.9 days         |
| Full fine-tune 0.6B on 100M tokens (6·N·D)                 | BF16     | 3.60×10^17 | 2.4 h             |
| LoRA fine-tune Qwen3-8B on 100M tokens (≈4·N·D)            | BF16     | 3.28×10^18 | 21.7 h            |
