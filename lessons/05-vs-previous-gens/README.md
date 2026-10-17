# 05 · GB10 vs A100, H100 and B200

**Goal:** put the numbers *we measured* next to the previous generations, and see what each generation added.

```bash
uv run -q lessons/05-vs-previous-gens/compare.py     # needs lessons 02 and 04 results
```

The A100, H100 and B200 numbers are NVIDIA's dense peaks from [specs.json](specs.json), with sources inside. GB10's numbers are measured here.

![comparison](results/comparison.png)

| Chip | Year | BF16 | FP8 | FP4 | TFLOPS/W | Memory | Bandwidth | 70B@4-bit, 1 user |
|---|---|---|---|---|---|---|---|---|
| A100 SXM | 2020 | 312 | – | – | 0.8 | 80 GB | 2,039 GB/s | ~58 tok/s |
| H100 SXM | 2022 | 989 | 1,979 | – | 2.8 | 80 GB | 3,350 GB/s | ~96 tok/s |
| B200 | 2024 | 2,250 | 4,500 | 9,000 | 9.0 | 180 GB | 7,700 GB/s | ~220 tok/s |
| **GB10 (measured)** | 2025 | 84 | 167 | 296 | 3.5 | **128 GB** | 217 GB/s | ~6 tok/s |

Full table: [comparison.md](results/comparison.md).

## What each generation added

| Generation | New tensor-core formats | Other big additions |
|---|---|---|
| **Ampere** (A100, 2020) | TF32, BF16 | 2:4 sparsity, MIG (split one GPU into seven) |
| **Hopper** (H100, 2022) | **FP8** | Transformer Engine (automatic FP8 scaling), TMA (an async memory-copy engine), `wgmma` (128 threads issue one big MMA) |
| **Blackwell** (B200, 2024) | **FP4, FP6, block-scaled MX and NVFP4** | `tcgen05` + Tensor Memory, 2 dies as one GPU, NVLink 5 (1.8 TB/s per GPU) |
| **Blackwell GB10** (2025) | Same formats as B200 | CPU + GPU in one package, 128 GB unified memory, desk-sized, ~140 W |

The pattern: **each generation adds a smaller number format and doubles throughput per format.** From A100 BF16 to B200 FP4, peak AI maths grew **~29×** in four years. Memory bandwidth grew only **~3.8×**. That gap is why quantization matters more every year.

## How to read the comparison

- **GB10 is not a small B200.** In raw speed a 2020 A100 still beats it at BF16 (312 vs 84). GB10 has ~1/30 of B200’s FP4 throughput and ~1/35 of its bandwidth.
- **What GB10 sells is 128 GB in a box on your desk.** An A100 or H100 has 80 GB, so a 70B model at 8-bit doesn't fit on one. A Spark holds it for ~$4k instead of ~$30k plus a server.
- **Efficiency is good.** At 3.5 TFLOPS/W, GB10 beats H100 (2.8), thanks to newer silicon (Blackwell vs Hopper) and FP4. B200 is still far ahead (9.0).
- **For one user chatting, bandwidth decides speed** (lesson 02). GB10 is ~15× slower than H100 at that, whatever its TFLOPS. That's why MoE models with few active parameters, plus 4-bit quantization, are the right fit for a Spark.

## Caveats

- Spec sheets are *peaks*. A real H100 reaches ~70-80% of 989 TFLOPS in BF16. Our GB10 numbers are real measurements, which flatters the other chips.
- "Watts" are datasheet board power for the big chips, but measured GPU power for GB10. That's close enough for the trend, not exact.
- The "70B@4-bit tok/s" column is an upper bound (bandwidth / 35 GB). Real numbers are lower.
- Lesson 13 can include an optional run of these same scripts on a rented H100 or B200 for a true side-by-side.
