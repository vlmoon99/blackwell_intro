# A middle recipe: NVFP4 experts, FP8 attention

**Extends:** [lesson 38, section 3](../../lessons/38-capstone/README.md#3-our-own-recipe-vs-nvidias-measured-against-the-original).

Lesson 38 built two 4-bit checkpoints of Qwen3.6-35B-A3B. Ours (attention in BF16) stayed closest to the original, but ran at half the single-user speed of NVIDIA's (attention in FP8). This extra asks whether one checkpoint can have both, and finds out where the speed goes.

    OUT=models/qwen3.6-35b-a3b-mid-nvfp4 bash lessons/38-capstone/quantize_own.sh --recipe mid   # ~10 min, needs the BF16 model
    NOBENCH= bash lessons/38-capstone/run.sh mid-tp1                                              # score + speed, ~25 min
    python3 extras/38-middle-recipe/bytes_per_token.py                                            # the bytes model below
    # sections 5 and 6: the same with --recipe midlm / midlm8, OUT=models/qwen3.6-35b-a3b-midlm[8]-nvfp4, run.sh midlm[8]-tp1

## 1. The recipe

`recipe_mid()` in [quantize_own.py](../../lessons/38-capstone/quantize_own.py): the same experts as ours (NVFP4 weights-only, `W4A16_NVFP4`), plus the attention and linear-attention projections in **FP8 (E4M3, one scale per tensor, weights and inputs)**, which is NVIDIA's choice. The router, the small linear-attention gates, vision and `lm_head` stay BF16, and so does the KV cache. ModelOpt exports it as `MIXED_PRECISION`, the same format as NVIDIA's.

## 2. Results

All on one Spark, scored by lesson 38's harness against the BF16 original served on two Sparks ([capstone.md](../../lessons/38-capstone/results/capstone.md), [vs_bf16_kl.md](../../lessons/38-capstone/results/vs_bf16_kl.md)):

| Checkpoint | Attention | `lm_head` | KV | Weights | GSM8K | MMLU | KL vs BF16 | Top-1 agree | tok/s, 1 user | tok/s, 32 users |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (lesson 38) | BF16 | BF16 | BF16 | 23.7 GB | 95.4 ± 1.8 | 84.1 ± 2.1 | **0.025** | **93.1%** | 39.6 | 462 |
| Middle (this extra) | FP8 | BF16 | BF16 | 22.5 GB | 96.0 ± 1.7 | 84.0 ± 2.1 | 0.030 | 92.2% | 61.2 | 520 |
| NVIDIA | FP8 | NVFP4 | FP8 | 22.0 GB | 96.0 ± 1.7 | 83.8 ± 2.1 | 0.041 | 90.3% | 77.8 | 493 |
| Middle + NVFP4 `lm_head` (section 5) | FP8 | NVFP4 | BF16 | 21.7 GB | 95.4 ± 1.8 | 84.1 ± 2.1 | 0.040 | 90.6% | **79.3** | 506 |
| **Middle + FP8 `lm_head` (section 6)** | FP8 | FP8 | BF16 | 21.9 GB | 95.2 ± 1.9 | 84.0 ± 2.1 | 0.032 | 91.9% | 74.4 | **526** |

1. **Quality lands in between, closer to ours.** Rounding attention to FP8 costs KL 0.005; NVIDIA's further choices (`lm_head` in 4 bits, FP8 KV cache) cost 0.011 more. The tasks still can't tell any of them apart.
2. **Single-user speed is 1.5× ours** (61 vs 40 tok/s), but still below NVIDIA's.
3. **At 32 users it is the fastest single-Spark checkpoint we measured** (520 tok/s vs NVIDIA's 493). Each is a single run, so read it as "as fast as NVIDIA's", not "faster".

## 3. The Marlin explanation was wrong

Lesson 38 first guessed that vLLM ran our experts with the slower Marlin kernel because our checkpoint wasn't `MIXED_PRECISION`, and NVIDIA's with something faster. The logs say otherwise. All three checkpoints, NVIDIA's included, print the same line:

    Using 'MARLIN' NvFp4 MoE backend out of potential backends: ['FLASHINFER_TRTLLM', 'FLASHINFER_CUTEDSL', ...]

On GB10 vLLM 0.23 uses Marlin for every NVFP4 weights-only MoE. The middle checkpoint is `MIXED_PRECISION` and still gets Marlin. So the kernel is not the difference. The bytes are.

## 4. Where the time goes: bytes per token

For one user, a decode step is bandwidth-bound. It reads every attention weight, `lm_head`, the shared experts and the 8 routed experts this token picked (of 256). [bytes_per_token.py](bytes_per_token.py) adds those up from the safetensors headers and divides by GB10's measured read bandwidth (260.8 GB/s, lesson 16, [common/gb10.py](../../common/gb10.py)):

| Checkpoint | Attention | `lm_head` | Experts read | **Read per token** | Bandwidth bound | Measured | Measured ÷ bound |
|---|---|---|---|---|---|---|---|
| Ours | 2.57 GB | 1.02 GB | 0.57 GB | **4.26 GB** | 16.4 ms | 25.2 ms | 1.54 |
| Middle | 1.29 GB | 1.02 GB | 0.57 GB | **2.99 GB** | 11.4 ms | 16.3 ms | 1.42 |
| NVIDIA | 1.34 GB | 0.29 GB | 0.62 GB | **2.37 GB** | 9.1 ms | 12.8 ms | 1.42 |
| Middle + NVFP4 `lm_head` | 1.29 GB | 0.29 GB | 0.57 GB | **2.25 GB** | 8.6 ms | 12.6 ms | 1.46 |
| Middle + FP8 `lm_head` | 1.29 GB | 0.51 GB | 0.57 GB | **2.48 GB** | 9.5 ms | 13.4 ms | 1.41 |

([bytes_per_token.json](bytes_per_token.json))

- **Middle and NVIDIA run at exactly the same efficiency** (1.42× the bound). The 3.5 ms gap between them is the 0.73 GB that `lm_head` costs in BF16 instead of NVFP4: 248,320 vocabulary rows × 2048, read in full for every token. This one layer is 1.5% of the parameters and 34% of what the middle checkpoint reads per token.
- **Ours is slightly less efficient** (1.54): BF16 attention matmuls at batch 1 run a little further from peak bandwidth than FP8 ones. That accounts for the rest of the 2× gap; the bytes alone would predict 1.8×.
- **The KV cache format barely matters here.** The benchmark's contexts are short (a few hundred tokens), so the KV reads are small next to the weights. At long contexts NVIDIA's FP8 KV would pull ahead further.

## What to take from it

- **In a sparse MoE, the dense parts set the single-user speed.** The experts are 80% of the file but only 0.57 GB per token. Attention and `lm_head` are what every token reads in full, so they're also where precision costs the most speed.
- **Measure the per-token bytes before blaming a kernel.** One division (bytes ÷ measured bandwidth) predicted all three checkpoints to within a constant factor, and showed that the "different kernel" story was wrong.
- **The next recipe was obvious:** the middle recipe plus `lm_head` in NVFP4. Section 5 measures it.

## 5. The last step: `lm_head` in NVFP4

`recipe_midlm()` in [quantize_own.py](../../lessons/38-capstone/quantize_own.py) is the middle recipe plus one more rule: `lm_head` gets NVFP4 weights-only, blocks of 16 (`W4A16_NVFP4`), the exact format of NVIDIA's `lm_head`. ModelOpt enabled 20,731 weight quantizers, one more than the middle recipe. The file shrank by 0.73 GB (22.46 → 21.73 GB), exactly the bytes the table above predicted.

| Step | Changed | KL vs BF16 | Top-1 agree | tok/s, 1 user |
|---|---|---|---|---|
| Ours | everything but the experts BF16 | 0.025 | 93.1% | 39.6 |
| Middle | + attention FP8 | 0.030 (+0.005) | 92.2% | 61.2 |
| Middle + NVFP4 `lm_head` | + `lm_head` NVFP4 | 0.040 (+0.010) | 90.6% | 79.3 |
| NVIDIA | + FP8 KV cache | 0.041 (+0.001) | 90.3% | 77.8 |

1. **Speed: NVIDIA's, as predicted.** 79.3 vs 77.8 tok/s for one user, 12.6 vs 12.8 ms per token. The bytes model (2.25 vs 2.37 GB per token) called it, and the efficiency stays at 1.4-1.5× the bound.
2. **Quality: NVIDIA's too.** KL 0.040 vs 0.041. So nearly all of NVIDIA's extra drift over the middle recipe comes from the 4-bit `lm_head`, and the FP8 KV cache adds almost nothing at these short contexts (a few hundred tokens; at long contexts the KV cache would weigh more).
3. **4 bits are expensive on `lm_head`.** Attention FP8 saved 1.28 GB per token for +0.005 KL; `lm_head` NVFP4 saved 0.73 GB for +0.010, about 3.5× the drift per gigabyte saved. `lm_head` writes the logits directly, so its rounding errors land on the output distribution with no later layer to absorb them. (Section 6 shows it's the 4 bits, not the layer: FP8 rounds `lm_head` as cheaply as it rounds attention.)
4. **The tasks still can't tell any of them apart** (GSM8K 95.4 ± 1.8, MMLU 84.1 ± 2.1), and 32-user throughput stays in the same ~500 tok/s band (506).

You have now rebuilt NVIDIA's recipe from its parts and measured what each part costs. Section 6 tries the one part NVIDIA didn't.

## 6. `lm_head` in FP8: the sweet spot

`recipe_midlm8()`: the middle recipe plus `lm_head` in FP8 (E4M3, one scale per tensor, weights and inputs), the same format as the attention projections. 0.51 GB instead of BF16's 1.02 GB or NVFP4's 0.29 GB; the file is 21.95 GB.

| Checkpoint | `lm_head` | `lm_head` GB | KL vs BF16 | Top-1 agree | tok/s, 1 user | tok/s, 32 users |
|---|---|---|---|---|---|---|
| Middle | BF16 | 1.02 | 0.030 | 92.2% | 61.2 | 520 |
| **Middle + FP8 `lm_head`** | FP8 | 0.51 | **0.032** | 91.9% | 74.4 | **526** |
| Middle + NVFP4 `lm_head` | NVFP4 | 0.29 | 0.040 | 90.6% | **79.3** | 506 |
| NVIDIA | NVFP4 (+ FP8 KV) | 0.29 | 0.041 | 90.3% | 77.8 | 493 |

1. **Almost free in quality.** FP8 `lm_head` adds KL 0.002 to the middle recipe; NVFP4 adds 0.010, 5× as much. Per gigabyte saved, FP8 `lm_head` costs the same as FP8 attention (≈0.004 KL per GB). So `lm_head` is not unusually fragile. 4 bits are too coarse for it, and 8 bits are fine.
2. **96% of NVIDIA's single-user speed** (74.4 vs 77.8 tok/s) and **the best 32-user throughput of any single-Spark checkpoint** (526 tok/s, single runs, so read it as "tied with the middle recipe"). The bytes model predicted 72 tok/s; the measured 13.4 ms per token is 1.41× the bound, the same efficiency as the others.
3. **A gotcha that turned out not to matter:** vLLM runs the FP8 `lm_head` with FlashInfer's FP8 GEMM, whose autotuner has no tuned config for a 248,320-wide output and warns `No tuned config covers fp8_gemm ... falling back to runner=CutlassFp8GemmRunner ... perf cliff`. The measured efficiency says the fallback kernel is fine at batch 1. Always check a warning like this against a number before acting on it.

## What to take from it (all four steps)

| You want | Pick | KL | tok/s, 1 user |
|---|---|---|---|
| Closest to the original | Ours (experts NVFP4, everything else BF16) | 0.025 | 40 |
| **Close to the original and fast** | **Middle + FP8 `lm_head`** | **0.032** | **74** |
| Fastest single-user | Middle + NVFP4 `lm_head`, or NVIDIA's own | 0.040 | 78-79 |

- **Quantize each layer to the coarsest format that it tolerates, and measure "tolerates" with KL, not with tasks.** GSM8K and MMLU scored all five checkpoints the same.
- **The per-token bytes predict the speed; KL tells you the price.** Together they turn "which recipe?" into a table you can read off.
- **NVIDIA's choice is a reasonable point, not the only one.** One rule changed (`lm_head` FP8 instead of NVFP4) gives up 4% of single-user speed for a 20% smaller drift.
