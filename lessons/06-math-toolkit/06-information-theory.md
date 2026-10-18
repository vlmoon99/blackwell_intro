# 06.06 · Information theory

**Why on the Spark:** the training loss *is* cross-entropy, perplexity is just its exponential, and **KL divergence vs the BF16 model** is the main score we use to judge every quantized model in Part 7. Bits are also the currency of this whole series: fewer bits per weight means faster tokens.

## Surprise and entropy

```
surprise (information) of an outcome    I(x) = −log p(x)
entropy                                 H(p) = −Σ p(x) log p(x) = E[−log p]
```

- With `log₂` the unit is **bits**, with `ln` it's **nats** (`1 nat = 1.443 bits`). PyTorch losses use nats.
- H is the **average number of bits an ideal code needs per outcome**. A fair coin has 1 bit, a uniform choice among V options has `log₂ V` (32k vocab → 15 bits), and a certain outcome has 0.
- `2^H` (or `e^H` in nats) is the **effective number of choices**: a distribution with H = 3 bits is "as uncertain as" a fair pick among 8.

## Cross-entropy: the LM loss

```
H(p, q) = −Σ p(x) log q(x)         p = true distribution, q = model
```

Training data gives you one "true" token per position (p is one-hot), so the loss reduces to

```
loss = −(1/T) Σ_t log q(x_t | x_<t)          (nats per token)
```

That is exactly `F.cross_entropy(logits, targets)`. Minimizing it = maximum likelihood = making q close to the data distribution.

→ used in lessons 28-30 (training and fine-tuning loss).

## Perplexity

```
PPL = exp(cross-entropy in nats) = 2^(cross-entropy in bits)
```

**"Perplexity 8" means the model is, on average, as unsure as a fair choice among 8 tokens.** Lower is better, and 1 is perfect. Properties to remember:
- It depends on the tokenizer and the text, so compare PPL only between models with the **same tokenizer on the same text**.
- Small relative changes matter: +1% PPL from quantization is usually invisible in chat, and +10% is noticeable.
- PPL only looks at the probability of the *one* reference token, and ignores what the model does with the rest of the distribution.

→ used in lesson 19.

## KL divergence

```
KL(p ‖ q) = Σ p(x) log (p(x) / q(x)) = H(p, q) − H(p)        ≥ 0, = 0 only if p = q
```

- **Asymmetric:** `KL(p‖q) ≠ KL(q‖p)`. `KL(p‖q)` punishes q for putting *low* probability where p is high. That's the right direction when p is the reference model.
- **Cross-entropy = entropy + KL.** For a fixed teacher p, minimizing CE against p *is* minimizing KL. Distillation uses this (lesson 32).
- Units: nats per token (as computed below).

**Why KL vs BF16 is the main quantization score:**
1. It compares the **whole next-token distribution** at every position, not just whether one sampled answer happened to be right. That gives far less noise than task accuracy (chapter 05: 100 questions → ±9 points).
2. It needs **no labels**: run the BF16 model and the quantized model on the same text and compare their logits.
3. It catches damage that PPL hides. A quantized model can shuffle probability among wrong tokens and keep PPL almost the same, but KL sees it.

Report it like this:
- **mean KL** (overall),
- **p99 / max per-token KL** (rare catastrophic tokens: a mean of 0.01 can hide a few tokens at 2+),
- **top-1 agreement** (% of positions where the argmax is unchanged, which is what greedy decoding feels).

→ used in lessons 19, 20, 21.

## Bits per weight

```
bits/weight = (code bits) + (scale bits) / (block size) + (anything else)/(#weights)
NVFP4: 4 + 8/16 = 4.5         MXFP4: 4 + 8/32 = 4.25         FP8 per-tensor ≈ 8
model bytes ≈ params × bits/weight / 8
```

**Do 4-bit codes carry 4 bits?** Only if all 16 codes are used equally often. Information theory says the entropy of the code histogram is the true information content, and a lossless entropy coder (Huffman/ANS) could store the codes in that many bits. A **uniform** grid (INT4) over **bell-shaped** weights wastes capacity: most weights land in the few middle codes. Two fixes:
- **non-uniform grids** that place more levels near zero (FP4's 0, 0.5, 1, 1.5, 2, 3, 4, 6 is denser near zero; NF4 in QLoRA uses normal quantiles), and **small blocks with their own scales**, which stretch each block to fill the grid;
- **entropy coding / vector quantization** (e.g. EXL3's trellis codes), which gets closer to the true information content.

→ used in lessons 15, 21 (EXL3 vs NVFP4).

## Mutual information (one line)

`I(X;Y) = H(X) − H(X|Y) = KL(p(x,y) ‖ p(x)p(y))`: how much knowing Y reduces uncertainty about X. It's zero if and only if X and Y are independent.

## Run it

```bash
uv run -q lessons/06-math-toolkit/06_information_theory.py
```

Results: [results/06_information_theory.md](results/06_information_theory.md).

**(a) Teacher (stand-in for the BF16 model) vs noisy students (stand-ins for quantized models): 512 positions × 32,000-token vocab**

Teacher entropy is 1.634 nats = 2.357 bits per token. Teacher perplexity on text sampled from itself: 5.065.

| logit noise σ | mean KL(p‖q) nats | mean KL(q‖p) | p99 token KL | max token KL | top-1 agreement | perplexity | Δ perplexity |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 100.0% | 5.065 | +0.00% |
| 0.05 | 0.0007 | 0.0007 | 0.004 | 0.006 | 99.0% | 5.066 | +0.04% |
| 0.1 | 0.0027 | 0.0027 | 0.011 | 0.024 | 97.5% | 5.077 | +0.25% |
| 0.2 | 0.0105 | 0.0107 | 0.060 | 0.083 | 93.0% | 5.145 | +1.59% |
| 0.5 | 0.0606 | 0.0611 | 0.271 | 0.316 | 87.5% | 5.314 | +4.93% |
| 1 | 0.2332 | 0.2324 | 0.975 | 2.050 | 76.0% | 6.427 | +26.90% |
| 2 | 1.0137 | 1.1131 | 3.397 | 4.009 | 56.2% | 14.519 | +186.68% |

**(b) How many bits do 4-bit codes carry? (normal 4096×4096 weight, std 0.02)**

| FP4 magnitude | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|
| share of weights (NVFP4) | 6.8% | 13.4% | 12.7% | 11.7% | 15.1% | 15.3% | 13.8% | 11.2% |

| quantizer | bits stored per code | entropy of codes (bits) | unused capacity |
|---|---|---|---|
| NVFP4 (scale per 16) | 4 | 3.97 | 1% |
| INT4, one scale per tensor | 4 | 2.44 | 39% |

What the numbers show:
- **KL is a far more sensitive gauge than perplexity.** At σ = 0.1, perplexity moves only 0.25%, yet KL already registers 0.0027 nats and 2.5% of argmaxes flipped. Mean KL grows roughly as σ² (0.0027 → 0.0105 → 0.0606 for 0.1 → 0.2 → 0.5), as a second-order Taylor expansion predicts (chapter 02).
- **Watch the tail, not just the mean.** At σ = 1 the mean KL is 0.23 but the worst token is at 2.05 nats. Those are the tokens where a quantized model "goes off the rails".
- **Asymmetry shows only when the distributions differ a lot:** the two directions agree for small noise and split at σ = 2 (1.01 vs 1.11).
- **NVFP4 codes are almost fully used (3.97 of 4 bits).** FP4's denser-near-zero grid plus a scale per 16 values matches a bell shape well, so little is left for an entropy coder to squeeze. Per-tensor INT4 wastes 39% (2.44 bits of information in 4 bits of storage), because most weights sit in the middle few codes. This is why block-scaled, non-uniform 4-bit formats beat plain INT4 at the same size.

## Cheat sheet

| Concept | Formula |
|---|---|
| Surprise | `−log p(x)` |
| Entropy | `H(p) = −Σ p log p`; `2^H` = effective choices |
| Cross-entropy | `H(p,q) = −Σ p log q`; LM loss `−mean log q(x_t)` |
| Perplexity | `exp(CE_nats) = 2^(CE_bits)` |
| KL | `Σ p log(p/q) = H(p,q) − H(p) ≥ 0`, asymmetric |
| Nats ↔ bits | `1 nat = 1/ln 2 = 1.443 bits` |
| Mutual information | `I(X;Y) = H(X) − H(X\|Y)` |
| Bits/weight | `code bits + scale bits / block size` (NVFP4 4.5, MXFP4 4.25) |
| Model size | `params × bits/weight / 8` bytes |

## Go deeper

- Shannon (1948), *A Mathematical Theory of Communication*: still readable, and section 1 is all you need.
- Cover & Thomas, *Elements of Information Theory*, chapter 2: entropy, KL and mutual information properly.
- MacKay, *Information Theory, Inference, and Learning Algorithms* (free PDF on the author's site).
- Dettmers et al. (2023), *QLoRA*: the NF4 data type, a 4-bit grid built from normal quantiles.
- Hinton, Vinyals & Dean (2015), *Distilling the Knowledge in a Neural Network*: KL to a teacher as a training loss.
