# Why `norm: 2` broke lesson 20's checkpoint

**Extends:** [lesson 20, section E](../../lessons/20-own-recipe/README.md#e--a-checkpoint-that-loads-but-is-wrong).

Lesson 20 found that llm-compressor's importance-weighted NVFP4 search (`imatrix_mse`) produced a broken checkpoint (KL 2.10) with `observer_kwargs: {norm: 2}`, and a good one (KL 0.060) with the default `norm: 3`. The error sat on the high-activation input channels of the early `gate_proj` layers. This extra finds out why.

    bash extras/20-imatrix-norm2/run.sh          # probe.py in the bi-llmc image, ~5 min

## 1. The search, run by hand, is fine with `norm: 2`

[probe.py](probe.py) collects E[x²] per input channel the way the observer does (ultrachat, 64 samples), runs llm-compressor's own `_grid_search` from `observers/imatrix.py` on a few layers, and scores every result by the E[x²]-weighted relative error ([probe.json](probe.json)):

| Layer | max E[x²] / mean | search, norm 2 | search, norm 3 | stored, norm 2 (broken) | stored, norm 3 | stored, max ÷ 6 |
|---|---|---|---|---|---|---|
| `layers.1.mlp.gate_proj` | 1319 | 0.0022 | 0.0026 | **0.0813** | 0.0019 | 0.0025 |
| `layers.1.mlp.up_proj` | 1319 | 0.0437 | 0.0456 | **0.0092** | 0.0106 | 0.0164 |
| `layers.3.mlp.gate_proj` | 1838 | 0.0016 | 0.0018 | **0.0400** | 0.0018 | 0.0026 |
| `layers.20.mlp.gate_proj` | 277 | 0.0078 | 0.0079 | **0.0075** | 0.0076 | 0.0082 |
| `layers.1.self_attn.k_proj` | 941 | 0.0048 | 0.0050 | **0.0190** | 0.0047 | 0.0057 |

Two things don't add up. The search with `norm: 2` scores layer 1's `gate_proj` at 0.0022, yet the stored file has 0.081. And for `up_proj` the search scores *worse* than plain max ÷ 6 (0.044 vs 0.016), which should be impossible: max ÷ 6 is the search's first candidate (shrink 1.0). So the quantizer the search scores is not the quantizer that gets exported.

## 2. The search scores scales without the global scale, and FP8 rounding doesn't cancel

NVFP4 stores each block's scale in FP8 (E4M3), multiplied by one FP32 *global* scale per tensor so that the block scales use FP8's range well. The search skips the global scale; its comment says it "cancels out when using FP32 scales". It doesn't, because the block scales are still rounded to FP8, and rounding doesn't commute with multiplying by a global scale that isn't a power of two. One block with max |w| = 0.15, for the shrink factors the search tries:

| shrink p | scale the search scores (no global) | scale the export writes (with global) |
|---|---|---|
| 1.00 | 0.02539 | 0.02381 |
| 0.95 | 0.02344 | 0.02381 |
| 0.90 | 0.02344 | 0.02143 |
| 0.85 | 0.02148 | 0.02143 |
| 0.80 | 0.01953 | 0.01905 |

E4M3 has 3 mantissa bits, so neighbouring scales are 6-12% apart, the same size as the search's 5% steps. The search picks a shrink factor using one grid and the export applies it on another. Say the search picks p = 0.90 because it scores a 6% trim (0.0234 vs 0.0250). The export then writes 0.0214, a **14% clip of the block's largest weight**. For small blocks it's worse: a block with max 0.002 is scored with scale 0.125 instead of 0.0003 (everything rounds to zero), so the search can't rank its candidates at all.

## 3. Why only `norm: 2`, and only some layers

`norm` changes only *which* of these mismatched choices wins. With squared error, a moderate clip of the block's largest weight looks cheap next to finer steps for the other 15. On the off-grid scale it is a real clip, and that weight is often the one on a high-activation channel: in Qwen3-8B's layers 1-4 a few input channels carry 1,000-1,800× the mean E[x²], and `gate_proj` has its largest weights exactly there. Hence: broken in early `gate_proj`, fine almost everywhere else, KL 2.1 overall. With `norm: 3` the cubic penalty weighs one large error more heavily than many small ones, so clipping the largest weight looks more expensive and the mismatch happened not to hit those blocks (we checked the outcome, KL 0.060, not every block's choice). It is luck, not a fix: the search still scores the wrong grid.

Control: the same recipe with `observer_kwargs: {norm: 3.0}` set *explicitly* (`quantize.py imatrix-a16-norm3x`) rules out "setting observer_kwargs at all" as the cause: see the table in section 4.

## 4. Checkpoints, dequantized by us, exact KL vs BF16

([checkpoint_check.md](../../lessons/20-own-recipe/results/checkpoint_check.md), lesson 20's `check_checkpoint.py`)

| Checkpoint | `observer_kwargs` | KL check |
|---|---|---|
| llmc-nvfp4a16 (max ÷ 6, lesson 18) | - | 0.064 |
| own-imatrix-a16 | `{norm: 2.0}` | **2.10** |
| own-imatrix-a16-norm3 | none (default norm 3) | 0.060 |
| own-imatrix-a16-norm3x | `{norm: 3.0}`, set explicitly | 0.060 |

Setting `observer_kwargs` is not the problem; the value of `norm` is.

## What to take from it

- **A search must score the exact quantizer it exports.** Here the fix is one line in spirit: compute the tensor's global scale first (from its amax, as the export does) and pass it to `calculate_qparams` inside the search.
- **"It cancels out" is a claim to test.** Scaling commutes with FP32 arithmetic, not with rounding to a 3-bit-mantissa format.
- **Lesson 20's habit caught it**: score every checkpoint (KL) before trusting it, then localize the error by weighting it the way the model uses it (E[x²]).
