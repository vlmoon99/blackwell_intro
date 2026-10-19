# 20 · Your own recipe: measure, then choose

**Goal:** stop copying presets. Measure which parts of Qwen3-8B suffer most in 4 bits, test three ideas for doing better (smarter scales, mixed precision, other 4-bit formats), then build the two best ideas as real llm-compressor checkpoints and score them with the lesson 19 harness.

```bash
uv run -q --with transformers --with safetensors lessons/20-own-recipe/sensitivity.py   # step 1, ~30 min
bash lessons/20-own-recipe/quantize.sh                                                  # step 2, ~25 min
uv run -q lessons/19-eval-harness/eval.py --config lessons/20-own-recipe/eval.json \
    --out lessons/20-own-recipe/results/eval                                            # step 3, ~20 min
```

## 1. The measuring tool: fake quantization + exact KL

[sensitivity.py](sensitivity.py) loads the BF16 model once and **fake-quantizes** weights: quantize, dequantize straight back to BF16, put the result in the layer. The model computes in BF16 as before, but with exactly the rounding errors of the format. That's slow to run but quick to change: any layer, any format, in a fraction of a second, with no export and no engine.

It then runs 8 × 512 tokens of wikitext-2 and computes the **exact** KL divergence to the original over the full 151,936-token vocabulary (lesson 19 had to use the top 100 from vLLM). Two disjoint token sets: **select** is used to rank layers, and **check** is never used for choosing anything. Both lie past the 131k tokens lesson 19 evaluates on.

Only weights are quantized here; activations stay BF16. That isolates the weight recipe, which is the part we're choosing. Step 3 measures the real W4A4 checkpoints.

## 2. What step 1 found

### A · Which layers hurt? One linear at a time

Each of the 252 linears in NVFP4 alone, the other 251 in BF16 ([sensitivity.json](results/sensitivity.json)):

![sensitivity](results/sensitivity.png)

| Layer type | Share of the damage | Share of the parameters | Damage per parameter |
|---|---|---|---|
| q_proj | 11.7% | 8.7% | 1.4× |
| **k_proj** | 11.3% | **2.2%** | **5.2×** |
| **v_proj** | 12.7% | **2.2%** | **5.8×** |
| o_proj | 12.6% | 8.7% | 1.4× |
| gate_proj | 15.9% | 26.1% | 0.6× |
| up_proj | 16.9% | 26.1% | 0.6× |
| down_proj | 18.9% | 26.1% | 0.7× |

- **k_proj and v_proj are the most fragile per byte.** They are small (GQA: 8 KV heads vs 32 query heads) but every query head reads their output. An error in one KV head reaches four query heads, and lands in the KV cache for every later token.
- **Early MLPs (layers 2-16) are the hot zone; late attention layers barely care.** `L6.down_proj` alone is the single worst linear, 2.2× the next one ([most_sensitive.md](results/most_sensitive.md)). `down_proj` is also where lesson 15 found input channels with outsized weights.
- **Damage doesn't add up.** The 252 single-layer KLs sum to 0.285, but quantizing all of them at once gives 0.074, 4× less. Errors from different layers partly cancel, and later layers partly "absorb" earlier ones. So single-layer KL is good for *ranking*, not for *predicting* the total.

### B · One format everywhere, and three ways to pick NVFP4 scales

All 252 linears in one format ([uniform.md](results/uniform.md)):

| Format | Linear weights | KL select | KL check |
|---|---|---|---|
| FP8 (per channel) | 6.95 GB | 0.0071 | 0.0057 |
| NVFP4, scale = block max ÷ 6 (lessons 15-18) | 3.91 GB | 0.0742 | 0.0649 |
| NVFP4 + MSE scale search | 3.91 GB | 0.0703 | 0.0638 |
| **NVFP4 + importance-weighted search** | 3.91 GB | **0.0531** | **0.0450** |
| MXFP4 | 3.69 GB | 0.1759 | 0.1433 |
| INT4 g128 (round to nearest) | 3.58 GB | 0.1720 | 0.1446 |

**Scale search:** the default NVFP4 scale maps each block's largest value exactly to 6. Shrinking the scale (α = 0.70 … 1.00, 13 steps) clips that one value but gives the other 15 finer steps. Each block keeps the α with the smallest error.
- Plain squared error barely helps (−2%): it treats every weight as equally important.
- **Weighting the error by `E[x²]` of each input channel cuts KL by 31%** at zero cost in bytes or speed. A weight that multiplies a large activation matters more (the AWQ/GPTQ insight, → 06.08). The `E[x²]` per channel is collected in one calibration pass; llama.cpp calls it an "importance matrix".
- MXFP4 and INT4 g128 are 2.2× worse than NVFP4 for 5-8% fewer bytes. Blocks of 16 with an FP8 scale beat blocks of 32 with a power-of-two scale, or of 128 with integers (lesson 15, now measured at the model's output).

### C · Mixed precision: spend extra bytes where they hurt most

The unit is a **fused group** (qkv, o, gate_up or down of one layer, 144 in all): vLLM runs q/k/v as one matmul and gate/up as one, so they must share a format. Groups are ranked by damage per parameter from A, and the top ones go to FP8 until a budget is spent ([mixed.md](results/mixed.md)):

![pareto](results/pareto.png)

| FP8 budget | Groups in FP8 | Bits per weight | KL check | Random groups, same budget |
|---|---|---|---|---|
| 0% | 0 | 4.50 | 0.0638 | |
| 5% | 14 | 4.67 | 0.0593 | 0.0612 |
| **10%** | **26** | **4.84** | **0.0476** | 0.0573 |
| 20% | 62 | 5.19 | 0.0414 | 0.0482 |
| 40% | 90 | 5.89 | 0.0288 | |
| 100% (all FP8) | 144 | 8.00 | 0.0057 | |

- **10% of the parameters in FP8 removes 25% of the damage** for 0.34 extra bits per weight. Picking the same budget at random removes only 10%: the ranking does the work.
- At 10%, the picks are **25 qkv groups and `L6.down`** ([fp8_groups.json](results/fp8_groups.json)): A's "fragile per byte" result, turned into a recipe.
- "select" and "check" agree everywhere (check is even a little lower), so the choice isn't overfitted to the tokens it was made on.
- Compare the two ideas: importance-weighted scales (0.045, 4.50 bits) beat 10% FP8 (0.048, 4.84 bits) for free. They work on different things, so step 2 combines them.

## 3. Real checkpoints

Step 2 builds the two best ideas with llm-compressor ([quantize.py](quantize.py), same calibration data as lesson 18), and step 3 scores them with the lesson 19 harness against lesson 18's plain NVFP4 ([eval/comparison.md](results/eval/comparison.md), [eval/paired.md](results/eval/paired.md)):

| Checkpoint | Recipe | Size | KL vs BF16 | Perplexity | GSM8K | MMLU | tok/s, 1 user | tok/s, 32 users |
|---|---|---|---|---|---|---|---|---|
| BF16 | | 16.4 GB | ref | 10.19 | 94.0 | 71.1 | 14.0 | 398 |
| llmc-nvfp4 (lesson 18) | NVFP4 W4A4, scale = max ÷ 6 | 6.4 GB | 0.116 | 10.58 | 93.8 | 69.4 | 39.1 | 1,004 |
| **own-imatrix** | + importance-weighted scales | 6.4 GB | 0.110 | 10.49 | 93.6 | 68.6 | 39.2 | 1,003 |
| **own-mixed** | + FP8 for 26 sensitive groups | 6.7 GB | **0.097** | 10.47 | 93.6 | 68.6 | 36.9 | 952 |

- **Mixed precision did what step 1 promised**, in the real engine too: KL −17%, for 0.3 GB and 6% of single-user speed.
- **Importance-weighted scales did much less than promised:** −5% instead of −31%. Step 1 quantized weights only. These checkpoints are W4A4: every layer's *input* is rounded to NVFP4 too, and step 1 never saw that.
- **No task score moved.** All three NVFP4 rows are within each other's error bars on GSM8K and MMLU (paired vs BF16: −0.2 to −2.5 MMLU points, intervals ±1.6-1.8). A 17% lower KL is real (130k positions measure it precisely) but too small to show up on 1,140 questions. Better on the precise metric, invisible on the coarse ones: that's typical of recipe work.

### D · Where W4A4's damage comes from

To explain the gap, [activations.py](activations.py) adds activation quantization to step 1's setup (fake NVFP4 on every linear's input, blocks of 16 along the hidden dimension, as the kernel does) ([activations.md](results/activations.md)):

| Weights | Activations | KL check |
|---|---|---|
| BF16 | NVFP4 | 0.055 |
| NVFP4 | BF16 | 0.065 |
| NVFP4 | NVFP4 | **0.121** |
| NVFP4, importance-weighted | BF16 | 0.045 |
| NVFP4, importance-weighted | NVFP4 | 0.096 |

- **Activations do as much damage as weights.** Rounding only the activations costs 0.055, only the weights 0.065, and together they roughly add up (0.121). A weight recipe can fix at most about half of W4A4's damage.
- **The simulation matches the engine.** Fake W4A4 gives 0.121; the real checkpoint in vLLM gives 0.116. Weights-only fake NVFP4 gives 0.065; the real weights-only checkpoint (lesson 18's `nvfp4a16`, lesson 21) gives 0.0655. So step 1's tool predicts what vLLM will measure, which is what makes it worth building.
- In simulation, importance-weighted scales still help W4A4 by 21% (0.121 → 0.096). The real checkpoint got 5%: llm-compressor's `imatrix_mse` observer is a different search from ours: by default it minimizes a *cubic* error (`norm: 3`) and tries shrink factors over a much wider range (20 steps down to 5% of the block max, `maxshrink: 0.95`), where ours tries 0.70-1.00 with squared error. So our search is not what got exported.

### E · A checkpoint that loads but is wrong

`own-imatrix-a16` (weights-only NVFP4, importance-weighted, squared error) loads in vLLM without a warning and then scores KL **2.0**, perplexity 58 and GSM8K 17%: broken. What we checked so far:
- all 252 quantized layers dequantize (with our own code) to 9.3-11.5% error vs BF16, like every working checkpoint;
- every unquantized tensor (norms, embeddings, `lm_head`) is identical to the original;
- the block scales have the same statistics as the working weights-only checkpoint (no zeros, NaNs or subnormals; the same count at the FP8 maximum);
- q/k/v and gate/up share one global scale, as vLLM's fused layers need;
- `config.json` differs from the working one only in the observer's name, and listing the layers by name or as `Linear` makes no difference.

Then [check_checkpoint.py](check_checkpoint.py) took vLLM out of the picture: it loads the stored FP4 values and scales with *our* dequantization (lesson 15's format) into the plain PyTorch model and measures the exact KL ([checkpoint_check.md](results/checkpoint_check.md)):

| Checkpoint, dequantized by us | KL check |
|---|---|
| llmc-nvfp4a16 (lesson 18, scale = max ÷ 6) | 0.064 |
| own-imatrix-a16 | **2.10** |

**The file is broken; vLLM is innocent.** The working checkpoint reproduces the simulation (0.065) and vLLM (0.0655) exactly, so the check itself is sound. Yet every layer of the broken one has a normal *overall* error (9.3-11.5%). The only way both are true is that the error sits in the wrong *place*: on the input channels with large activations, the ones that matter most. That's what an importance-weighted search would do if the weights were applied the wrong way round. **Root cause not confirmed yet**, but now located. [weighted_error.py](weighted_error.py) weights each column's error by E[x²] of its input ([weighted_error.md](results/weighted_error.md), [weighted_error_worst.md](results/weighted_error_worst.md)). Plain error is the same for both checkpoints (0.0090 vs 0.0091, relative MSE), but the broken one's *weighted* error peaks at 0.083 in `layers.1.mlp.gate_proj` vs 0.0025 for the working one (33×), followed by `gate_proj` in layers 2-4 (15-29×). In those layers a few input channels carry huge activations (up to 1,468× the mean E[x²]) and also hold the layer's largest gate weights. The broken file clips exactly those weights: 24-34% error on them instead of 5%. `up_proj` reads the same input and is fine. An importance-weighted search should protect those weights, not clip them. **Then the one-setting test** (`quantize.py imatrix-a16-norm3`): the identical recipe with llm-compressor's default `norm: 3` instead of our `norm: 2`. Checked the same way ([checkpoint_check.md](results/checkpoint_check.md)):

| Checkpoint, dequantized by us | KL check |
|---|---|
| llmc-nvfp4a16 (scale = max ÷ 6) | 0.064 |
| own-imatrix-a16 (`norm: 2`) | **2.10** |
| own-imatrix-a16-norm3 (`norm: 3`, default) | **0.060** |

**The trigger is `norm: 2`.** With the default norm, the same importance-weighted search works and beats the plain max ÷ 6 scales by 6%, as the simulation predicted (smaller than its 21%, see D). Why squared error goes wrong inside llm-compressor's search, when our own squared-error search (step 1) is fine, is still open: the damage sits on the few high-activation columns of the early `gate_proj` layers. The practical rule: keep a library's defaults unless you have checked the change end to end.

**Why `norm: 2` breaks it** is worked out in [extras/20-imatrix-norm2](../../extras/20-imatrix-norm2/): the search scores block scales without the global scale, and FP8 rounding doesn't cancel, so the shrink factor it picks becomes a 6-14% larger clip once exported. With squared error that lands on the high-activation channels of the early `gate_proj` layers.

The general lesson stands either way: **"it loads" is not "it works"**. Score every checkpoint before you trust it; the harness caught this in the first 30 seconds of its KL measurement.

## Go deeper

- **Why not just keep the sensitive layers in BF16?** FP8 already has KL 0.006 for the *whole* model; BF16 would cost 2× FP8's bytes for almost nothing more.
- **Better ranking:** single-layer KL ignores interactions. A greedy search (quantize everything, then move the group that helps most to FP8, repeat) uses the real total at every step; it costs 144 KL runs per step.
- **What llama.cpp does:** its `--imatrix` quantization and per-tensor type choices (`Q4_K_M` keeps some `attn_v` and `ffn_down` at higher precision) are the same two ideas as B and C, found the same way.
- **Activations:** a W4A4 recipe can also choose per layer whether activations go to FP4 or FP8. Experiment: fake-quantize inputs with a forward pre-hook and redo A for activations.
