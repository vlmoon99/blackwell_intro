# A middle recipe: NVFP4 experts, FP8 attention

**Extends:** [lesson 38, section 3](../../lessons/38-capstone/README.md#3-our-own-recipe-vs-nvidias-measured-against-the-original).

Lesson 38 built two 4-bit checkpoints of Qwen3.6-35B-A3B. Ours (attention in BF16) stayed closest to the original, but ran at half the single-user speed of NVIDIA's (attention in FP8). This extra asks whether one checkpoint can have both, and finds out where the speed goes.

    OUT=models/qwen3.6-35b-a3b-mid-nvfp4 bash lessons/38-capstone/quantize_own.sh --recipe mid   # ~10 min, needs the BF16 model
    NOBENCH= bash lessons/38-capstone/run.sh mid-tp1                                              # score + speed, ~25 min
    python3 extras/38-middle-recipe/bytes_per_token.py                                            # the bytes model below
    # section 5: the same with --recipe midlm, OUT=models/qwen3.6-35b-a3b-midlm-nvfp4, run.sh midlm-tp1

## 1. The recipe

`recipe_mid()` in [quantize_own.py](../../lessons/38-capstone/quantize_own.py): the same experts as ours (NVFP4 weights-only, `W4A16_NVFP4`), plus the attention and linear-attention projections in **FP8 (E4M3, one scale per tensor, weights and inputs)**, which is NVIDIA's choice. The router, the small linear-attention gates, vision and `lm_head` stay BF16, and so does the KV cache. ModelOpt exports it as `MIXED_PRECISION`, the same format as NVIDIA's.

## 2. Results

All on one Spark, scored by lesson 38's harness against the BF16 original served on two Sparks ([capstone.md](../../lessons/38-capstone/results/capstone.md), [vs_bf16_kl.md](../../lessons/38-capstone/results/vs_bf16_kl.md)):

| Checkpoint | Attention | `lm_head` | KV | Weights | GSM8K | MMLU | KL vs BF16 | Top-1 agree | tok/s, 1 user | tok/s, 32 users |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (lesson 38) | BF16 | BF16 | BF16 | 23.7 GB | 95.4 ± 1.8 | 84.1 ± 2.1 | **0.025** | **93.1%** | 39.6 | 462 |
| **Middle (this extra)** | FP8 | BF16 | BF16 | 22.5 GB | 96.0 ± 1.7 | 84.0 ± 2.1 | 0.030 | 92.2% | 61.2 | **520** |
| NVIDIA | FP8 | NVFP4 | FP8 | 22.0 GB | 96.0 ± 1.7 | 83.8 ± 2.1 | 0.041 | 90.3% | 77.8 | 493 |
| Middle + NVFP4 `lm_head` (section 5) | FP8 | NVFP4 | BF16 | 21.7 GB | 95.4 ± 1.8 | 84.1 ± 2.1 | 0.040 | 90.6% | **79.3** | 506 |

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
3. **`lm_head` is the most expensive layer to round, per byte.** Attention FP8 saved 1.28 GB per token for +0.005 KL; `lm_head` NVFP4 saved 0.73 GB for +0.010, about 3.5× the drift per gigabyte saved. That makes sense: `lm_head` writes the logits directly, so its rounding errors land on the output distribution with no later layer to absorb them.
4. **The tasks still can't tell any of them apart** (GSM8K 95.4 ± 1.8, MMLU 84.1 ± 2.1), and 32-user throughput stays in the same ~500 tok/s band (506).

**So the summary of lesson 38's comparison:** you have rebuilt NVIDIA's recipe from its parts and measured what each part costs. You choose by what matters to you:

- Speed first (chat, one user): middle + NVFP4 `lm_head`, or NVIDIA's own. They are the same thing.
- Closest to the original while still fast: the middle recipe (KL 0.030, 61 tok/s).
- Closest to the original at any speed: ours (KL 0.025, 40 tok/s).

**Untested in-between:** `lm_head` in FP8 (0.51 GB, about 72 tok/s predicted by the bytes model). If FP8 rounds `lm_head` as gently as it rounds attention, it would keep most of the middle recipe's quality at about 90% of NVIDIA's speed.
