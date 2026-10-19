# 31 · Low-precision training: FP8 and NVFP4

**Goal:** train lesson 28's GPT with its matmuls in FP8 and in NVFP4, on the same tokens as BF16, and measure two things: does the loss still go down as far, and does it get faster? Then take NVIDIA's NVFP4 *training* recipe apart, one technique at a time, and see which ones matter.

```bash
uv run -q lessons/31-low-precision-training/check.py                         # building blocks, 1 min
uv run -q --with torchao lessons/31-low-precision-training/run.py            # 10 training runs + matmul benchmark, ~2 h
uv run -q --with torchao lessons/31-low-precision-training/run.py --smoke    # tiny model, 12 steps each, saves nothing
```

`--with torchao` adds only torchao 0.18 (no second PyTorch); its float8 training runs on GB10 with the course's torch 2.14, eager and compiled.

## 1. Three matmuls per layer, three precision choices

Training a linear layer `y = X·Wᵀ` runs three matmuls per step (→ 06.09):

| Matmul | What it computes | Sums over | FP8 recipe | NVFP4 recipe |
|---|---|---|---|---|
| forward | `y = X · Wᵀ` | hidden size K | E4M3 × E4M3 | NVFP4 × NVFP4, round to nearest |
| dgrad | `dX = G · W` | outputs N | **E5M2** × E4M3 | NVFP4 gradients, **stochastic rounding** |
| wgrad | `dW = Gᵀ · X` | **tokens** M | E5M2 × E4M3 | NVFP4, stochastic rounding, **Hadamard transform** first |

- **Gradients need range more than precision**, so FP8 recipes store them in E5M2 (max 57,344, 2 mantissa bits) and activations/weights in E4M3 (max 448, 3 bits). On GB10, `torch._scaled_mm` accepts E4M3×E4M3 and E5M2×E4M3 but refuses E5M2×E5M2.
- **Scaling:** every operand is divided by `amax / format max` so its largest value lands at the top of the range. *Dynamic* scaling (ours, and torchao's default) measures `amax` on the tensor itself each time, which costs one extra read. *Delayed* scaling reuses the `amax` from the last few steps, which avoids that read but can overflow when values jump.
- The master weights stay FP32 and AdamW updates them in FP32. Only the matmul *inputs* are low precision.

[lowp.py](lowp.py) implements all of it in ~150 lines. `FP8Linear` runs all three matmuls on the FP8 tensor cores (`torch._scaled_mm`). `NVFP4Linear` *simulates* NVFP4 (quantize, dequantize, BF16 matmul), so its loss is exact but its speed says nothing about real FP4 hardware; section 4 measures the hardware separately.

## 2. NVIDIA's NVFP4 recipe, piece by piece

NVIDIA's 2025 paper *"Pretraining Large Language Models with NVFP4"* reports a 12-billion-parameter model trained on 10 trillion tokens in NVFP4, with a loss curve close to FP8. Its recipe adds four things to plain NVFP4. We turn them on one at a time (`NVFP4_MODES` in lowp.py):

| Variant | Forward | Backward | Stochastic rounding | Hadamard on wgrad | 16×16 weight tiles | BF16 layers |
|---|---|---|---|---|---|---|
| `nvfp4-fwd` | NVFP4 | BF16 (straight-through) | | | | |
| `nvfp4-rtn` | NVFP4 | NVFP4 | | | | |
| `nvfp4-sr` | NVFP4 | NVFP4 | ✓ | | | |
| `nvfp4-sr-rht` | NVFP4 | NVFP4 | ✓ | ✓ | | |
| `nvfp4-recipe` | NVFP4 | NVFP4 | ✓ | ✓ | ✓ | |
| `nvfp4-recipe-last-bf16` | NVFP4 | NVFP4 | ✓ | ✓ | ✓ | last block |

`nvfp4-fwd` is what lesson 32 uses for QAT: the forward pass sees the rounding errors, while the backward pass pretends the rounding wasn't there (the *straight-through estimator*).

## 3. The building blocks, checked

[check.py](check.py), all measured ([check.md](results/check.md)):

| Check | Result |
|---|---|
| Our fast fake-NVFP4 vs lesson 15's quantizer | 100.0000% identical values |
| NVFP4 error on Gaussian data | 9.5% (as in lesson 15) |
| **Stochastic rounding:** error of the *average* of 2,000 roundings | **0.7%**, and it keeps falling with more rounds |
| Round to nearest, same values | 10.2%, the same every time |
| 16×16 tiles: `fq(W)ᵀ == fq(Wᵀ)` | True |
| 1D blocks: `fq(W)ᵀ` vs `fq(Wᵀ)` | 13% apart: forward and backward would use different weights |
| Hadamard transform: `A·Bᵀ` unchanged | 3e-7 (float32 rounding) |
| FP8 linear vs BF16: y / dX / dW | 3.7% / 5.9% / 5.9% |
| NVFP4, full recipe: y / dX / dW | 14.6% / 17.7% / 16.7% |

- **Stochastic rounding makes each value worse but the average right.** It rounds 2.3 up to 3 with probability 0.3 and down to 2 with probability 0.7. One rounding has *more* error than round-to-nearest (dX 19% vs 16% above), but there's no systematic bias. Gradients are summed over thousands of steps, so a bias would add up and an unbiased error averages out. That's why the recipe uses it for gradients only.
- **Why the 16×16 tiles:** with 1D blocks, the forward pass quantizes `W` in blocks along K, and the backward pass needs `Wᵀ` in blocks along N, which is a second, different rounding of the same weight (13% apart here). Square tiles make both the same tensor.
- **The Hadamard transform didn't help on synthetic data.** The error of an NVFP4 product `A·Bᵀ`, plain / with a random 16-point Hadamard transform:

| Distribution of A | Plain | With RHT |
|---|---|---|
| Gaussian | 13.4% | 13.5% |
| rare spikes ×50 (1 in 256) | 11.6% | 13.9% |
| heavy tail (Student-t, 3 dof) | 13.1% | 13.7% |
| per-token scale (log-normal) | 11.4% | 13.7% |

  A 16-point transform only mixes values *inside* a block, so an outlier is smeared over its own 16 neighbours instead of removed, and blocks without outliers gain nothing. The paper reports that the transform helps the wgrad matmul *in long, large-scale runs*, and that applying it elsewhere hurt. We can't reproduce a 10T-token run on one desk, so the training runs below are the honest test at our scale.

## 4. Training: same model, same 16 M tokens

Lesson 28's `base` GPT (57 M parameters, byte-level TinyStories), batch 32 × 512, 1,000 steps, AdamW, identical seed and data order for every run. Only the 32 block linears change precision; embedding, attention maths, norms and the output head stay BF16.

![training](results/training.png)

| Variant | Final val loss | vs BF16 | Tokens/s | Speed vs BF16 eager |
|---|---|---|---|---|
| bf16 | 0.610 | | 46,262 | 1.00× |
| bf16-compiled | 0.611 | +0.001 | 94,545 | 2.04× |
| fp8-ours | 0.623 | +0.013 | 29,270 | 0.63× |
| fp8-torchao-compiled | 0.618 | +0.008 | 78,925 | 1.71× |
| nvfp4-fwd (forward only, = QAT) | 0.619 | +0.009 | 39,924 | 0.86× |
| nvfp4-rtn (everything NVFP4, round to nearest) | **0.636** | **+0.026** | 23,454 | 0.51× |
| nvfp4-sr (+ stochastic rounding of gradients) | **0.621** | **+0.011** | 17,647 | 0.38× |
| nvfp4-sr-rht (+ Hadamard on wgrad) | 0.622 | +0.012 | 15,004 | 0.32× |
| nvfp4-recipe (+ 16×16 weight tiles) | 0.629 | +0.019 | 14,977 | 0.32× |
| nvfp4-recipe-last-bf16 (+ last block in BF16) | 0.626 | +0.016 | 16,351 | 0.35× |

Full table: [training.md](results/training.md); every run's loss curve is in `results/raw/`. No run diverged. One seed per variant: `bf16` and `bf16-compiled` compute the same thing with different kernels and end 0.001 apart (0.016 apart at step 200), so treat differences under ~0.005 as noise.

### What you're seeing

1. **Low precision costs a little loss, and the order follows the bits.** FP8 ends 0.008-0.013 above BF16, NVFP4 0.009-0.026. At 16 M tokens these are small but real gaps: they're larger than the BF16-vs-BF16 noise and they're there for the whole second half of training.
2. **Stochastic rounding is the piece that matters.** Rounding *gradients* to nearest NVFP4 (`nvfp4-rtn`) is the worst run, +0.026. The same thing with stochastic rounding (`nvfp4-sr`) more than halves the gap to +0.011. That's section 3's check playing out over 1,000 steps: each stochastically rounded gradient is noisier, but round-to-nearest's bias adds up step after step, and stochastic rounding's error averages out.
3. **The Hadamard transform didn't help here** (+0.012 vs +0.011, within noise), matching section 3's synthetic test. The paper's claim is about wgrad at large scale; this model's activations are small and well-behaved, so there are few outliers for it to spread.
4. **The full recipe is not the best variant at this size.** Adding 16×16 weight tiles made it worse (+0.019), and keeping the last block in BF16 only partly helped (+0.016). Likely reason: a square tile shares one scale across 256 weights instead of 16, so the forward-pass weights are coarser (section 3: forward error 14.6% vs 14.0%). Here that costs more than the forward/backward mismatch it removes. At 12 B parameters and 10 T tokens the trade-off can go the other way; one 57 M-parameter run can't test the paper's setting.
5. **Rounding only the forward pass is cheap in loss** (`nvfp4-fwd`, +0.009, about as good as FP8). The gradients the model learns from stay BF16. That's QAT, and it's why lesson 32 can use it to adapt a model to NVFP4 inference.

**Why everything low-precision is *slower* here:**
- **The NVFP4 runs are simulated.** Every NVFP4 matmul quantizes its operands in PyTorch, dequantizes them back to BF16 and runs a *BF16* matmul. Their speed measures that extra work, not FP4 hardware, and says nothing about real FP4 training speed. The "model TFLOPS" column for them is not a hardware number.
- **Our FP8 is real but unfused.** `fp8-ours` (0.63×) runs every matmul on the FP8 tensor cores, but each operand first goes through `amax`, a divide and a cast as separate PyTorch kernels: three extra passes over memory per operand, per matmul, per step. torchao compiles those casts into neighbouring kernels and gets FP8 to 1.71× of eager BF16, but it still trails compiled BF16 (2.04×).
- **The matmuls are small** (K = 768). Section 5 shows how little FP8 can win at this size once quantization is counted.

## 5. Where low precision is faster on GB10

[bench_gemm.py](bench_gemm.py) times the matmuls a training step runs, on the real tensor cores.

| Matmul | M × K × N | BF16 TFLOPS | FP8 GEMM only | FP8 incl. quantize | NVFP4 GEMM only | NVFP4 incl. PyTorch quantize |
|---|---|---|---|---|---|---|
| tiny GPT qkv | 16384 × 768 × 2304 | 63 | 98 (1.6×) | 27 | 127 (2.0×) | 4 |
| tiny GPT gate_up | 16384 × 768 × 4096 | 69 | 106 (1.5×) | 39 | 129 (1.9×) | 6 |
| tiny GPT down | 16384 × 2048 × 768 | 89 | 136 (1.5×) | 12 | 235 (2.7×) | 1 |
| Qwen3-8B gate_up | 8192 × 4096 × 24576 | 93 | 156 (1.7×) | 71 | **306 (3.3×)** | 11 |
| Qwen3-8B down | 8192 × 12288 × 4096 | 93 | 181 (1.9×) | 40 | **308 (3.3×)** | 5 |

Full table: [gemm.md](results/gemm.md).

1. **The tensor cores themselves deliver.** On Qwen3-8B-sized matmuls FP8 runs 1.7-1.9× and NVFP4 3.3× faster than BF16, close to lessons 09-13's 2× and 4×. At the tiny GPT's sizes the gains shrink (1.5-1.6× and 1.9-2.7×): the matrices are too small to keep 48 SMs busy at the higher rate.
2. **Unfused quantization eats the whole gain, and more.** Counting a plain-PyTorch quantization of both operands, FP8 drops *below* BF16 everywhere (12-71 TFLOPS), and NVFP4 with lesson 15's quantizer falls to 1-11 TFLOPS. A matmul reads each operand once; a separate quantization pass reads it, writes a new copy and makes the matmul read that. Production kernels fuse the quantization into the operation that produces the tensor (the previous matmul's epilogue or the norm), so it costs almost nothing.
3. **What real FP4 training would need on GB10:** fused quantize (and Hadamard) kernels plus the FP4 GEMM for all three matmuls. With those, the GEMM-only column is the ceiling: ~3× on large matmuls, much less on small ones. Our simulated runs answer the *loss* question only.

## Go deeper

- **Production FP8 training:** torchao's `convert_to_float8_training` (used above) and NVIDIA Transformer Engine both do this with fused cast kernels and optional delayed scaling. Megatron-LM trains with FP8 at scale.
- **Real NVFP4 training kernels** need `tcgen05`-class tensor cores and fused quantize/RHT kernels (Transformer Engine on B200). GB10 has the FP4 MMA instructions (lessons 12-13) but not that software stack yet; a fused Triton quantizer plus `tl.dot_scaled` (lesson 09) is the do-it-yourself route.
- **Try it:** `--steps 4000` makes the gaps between NVFP4 variants clearer; differences of a few thousandths in loss after 16 M tokens can grow or shrink with more data.
