# 27 · Speculative decoding: draft models, n-grams, EAGLE, MTP

**Goal:** make one user's tokens come out faster *without changing a single output token*. A cheap guesser proposes the next few tokens; the real model checks all of them in one forward pass and keeps the ones it agrees with. Built on lesson 23's engine: the rule, a proof that it's exact, and measurements of when it pays off on GB10.

```bash
uv run -q --with safetensors --with transformers lessons/27-speculative-decoding/check.py   # exactness, ~2 min, Qwen3-0.6B
uv run -q --with safetensors --with transformers lessons/27-speculative-decoding/run.py     # speed, ~15 min, idle GPU
```

Files: [spec.py](spec.py) (draft-model, n-gram and sampling speculation on top of lesson 23's `Qwen3`), [check.py](check.py) (exactness), [run.py](run.py) (speed).

## 1. Why checking k tokens costs the same as making one

Lesson 16: a decode step reads every weight once, and at batch 1 that reading *is* the time. Feeding the model 5 tokens instead of 1 reads the same weights, does 5× the (tiny) maths, and takes about the same time.

Measured ([costs.md](results/costs.md), 512 tokens of context, eager forward):

| Qwen3-8B, tokens in one forward | 1 | 2 | 3 | 4 | 5 | 7 | 9 |
|---|---|---|---|---|---|---|---|
| ms | 77.1 | 74.8 | 75.1 | 75.4 | 75.4 | 75.6 | 75.8 |
| × one token | 1.00 | 0.97 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 |

Checking 9 tokens costs **the same** as producing 1 (the 1-token row is even slightly slower: one-row matmuls pick weaker kernels, lesson 16 point 3). The draft, Qwen3-0.6B, takes **10.8 ms per token (c = 0.14)** as a CUDA graph.

So a round goes: the draft proposes k tokens `d1 … dk`, the target runs **one** forward over `[current, d1 … dk]`, and that gives its own choice at every one of the k+1 positions. Keep the drafts up to the first disagreement, then take the target's own token there for free. Even if every draft is wrong, the round still yields one correct token. It's never worse than plain decoding, apart from the drafting cost.

**How many tokens per round?** If each draft is accepted independently with probability α (→ 06.04: a geometric series):

```
E[tokens per target forward] = 1 + α + α² + … + α^k = (1 − α^(k+1)) / (1 − α)
speed-up ≈ E[tokens] / (k·c + v)        c = draft step ÷ target step,  v = verify (k+1 tokens) ÷ target step ≈ 1
```

[check_formula.md](results/check_formula.md) checks the formula against a simulation (200k rounds each): α = 0.7, k = 4 → 2.773 predicted, 2.775 simulated; α = 0.9, k = 8 → 6.126 vs 6.125. The formula says it all: **acceptance is everything**, and a larger k only helps while α is high. At α = 0.5 you never get more than 2 tokens per round, however large k is.

## 2. Exact, not approximate

### Greedy: the target decides every token

A token is only ever emitted if it's the target's own argmax given everything before it (accepted drafts are checked against exactly that). So greedy speculation must produce the target's greedy output. [check_exact.md](results/check_exact.md) tests it on Qwen3-0.6B, k = 4, 96 tokens, with three drafters: the model itself (a perfect guesser), a broken guesser (its first 8 of 28 layers) and n-gram lookup (section 3):

| Prompt | Drafter | Acceptance | Tokens per target forward | Tokens = target's argmax given own prefix | Mismatches with top-2 gap ≥ 0.5 |
|---|---|---|---|---|---|
| code | none (plain greedy) | - | 1.00 | 95 / 96 | 0 |
| code | same model | 97.5% | 4.80 | 95 / 96 | 0 |
| code | 8-layer copy | 0.3% | 1.01 | 95 / 96 | 0 |
| code | n-gram | 15.1% | 1.23 | 95 / 96 | 0 |
| prose | none (plain greedy) | - | 1.00 | 91 / 96 | 0 |
| prose | same model | 90.5% | 4.57 | 93 / 96 | 0 |
| repetitive | none (plain greedy) | - | 1.00 | 95 / 96 | 0 |
| repetitive | same model | 100% | 4.80 | 92 / 96 | 0 |
| repetitive | n-gram | 53.0% | 2.13 | 91 / 96 | 0 |

- **The drafter changes the speed, never the text.** A perfect drafter gives 4.8 tokens per target forward (close to the k + 1 = 5 maximum), a useless one 1.01, and the output is the target's either way.
- **"Identical to plain greedy, token by token" is the wrong test**, and the table shows why it fails: plain greedy itself disagrees with a full forward pass at 1-5 places. Those are **near-ties**: the top two logits differ by less than 0.5 (0.0-0.25 at the first divergences here), and BF16 rounding (→ 06.07) depends on whether the model processed 1 token or 5 at once. After a tie breaks differently, the two texts continue differently, each correctly. The right test is the one in the last two columns: every emitted token is the target's top choice, except at ties, for speculation exactly as for plain decoding.

### Sampling: accept with probability p/q

With sampling, "does the draft match the target's choice?" has no meaning. The rule that keeps the output distribution *exactly* the target's (Leviathan et al. 2023; Chen et al. 2023):

```
draft samples x from its distribution q
accept x with probability min(1, p(x) / q(x))           p = target's distribution
if rejected: sample from normalize(max(0, p − q))       the probability mass q under-covered
```

Why it works: x comes out of the first line with probability `min(q(x), p(x))`, and the rejection branch adds exactly the missing `p(x) − min(q(x), p(x))`. The expected acceptance is `Σ min(p, q) = 1 − TV(p, q)`, so acceptance *is* how similar the two models' distributions are (→ 06.06).

[check_rule.md](results/check_rule.md), 200,000 samples per case, vocabulary of 8:

| Case | TV(draft, target) | Acceptance (= 1 − TV) | TV(output, target) | TV of 200k samples drawn from the target itself |
|---|---|---|---|---|
| 0 | 0.550 | 0.448 | 0.0022 | 0.0021 |
| 1 | 0.241 | 0.758 | 0.0020 | 0.0010 |
| 2 | 0.794 | 0.206 | 0.0017 | 0.0018 |

The output's distance from the target is the same as sampling noise, even when the draft is a terrible match (case 2: 79% different, only 21% accepted). The engine's one-token function `accept_or_resample` gives 0.0040 on 20,000 samples, also at noise level.

> **A bug this lesson found in lesson 23.** The first version of this lesson's checks failed badly: speculative output diverged from plain greedy after 2 tokens, with top-2 gaps of 3+ logits, far too big to be rounding. The culprit was lesson 23's CUDA-graph decode step, which this lesson uses for the draft model and the baseline. A CUDA graph stores raw GPU addresses. Every tensor it reads must stay alive as long as the graph does. Lesson 23's `graph_step` created `ar = torch.arange(bucket)` (used for the attention mask) and referenced it only from the inner `run()` function, which Python frees when `graph_step` returns. The memory went to the next allocation, and every replay after the first built its mask from whatever was there. It passed lesson 23's own checks by luck: an eager forward between replays happened to rewrite that memory with suitable values. [spec.py](spec.py)'s `graph_step` is the fixed copy (`step.keep_alive = (ar, …)`), and lesson 23's `graph_step` now has the same fix. The general rule: **when capturing a graph, keep a reference to every input tensor for the graph's whole life.**

## 3. Drafting without a draft model: n-gram (prompt lookup)

Much of what a model writes is already in its context: code it's editing, a document it's summarizing, a list it's repeating. `ngram_propose` takes the last 3 tokens (falling back to 2, then 1), finds their most recent earlier occurrence, and proposes the k tokens that followed. No second model, no extra memory, microseconds per guess. The table above already shows the pattern: 53% acceptance on the repetitive prompt, 15% on code written from scratch.

## 4. Measured on GB10: Qwen3-8B with Qwen3-0.6B as draft

![speed](results/speed.png)

One run of 256 new tokens per configuration, batch 1, plain decoding = lesson 23's CUDA-graph loop at **13.5 tok/s**. Best k per method (full table: [speed.md](results/speed.md)):

| Prompt | Draft model (0.6B), greedy | Draft model, sampling t = 0.8 | n-gram lookup, greedy |
|---|---|---|---|
| code (write a CSV parser) | **2.03×** at k = 8 (2.01× at k = 4) | 2.27× at k = 6 | 1.16× at k = 6-8 |
| prose (a short story) | **1.49×** at k = 3 | 1.47× at k = 2 | 0.99× (any k) |
| repetitive (rewrite a config) | **2.04×** at k = 6 (1.99× at k = 4) | 2.61× at k = 6 | 1.48× at k = 8 |

The cost model, checked ([analysis.md](results/analysis.md), from `analyze.py`): for every draft-model row, the per-position acceptance α implied by the measured tokens per forward, and the speed-up `tokens per forward ÷ (k·c + v)` predicts:

| Prompt | Implied α (k = 1 … 8) | Measured ÷ predicted speed-up |
|---|---|---|
| code | 0.74-0.83 | 0.88-0.98 |
| prose | 0.50-0.60 | 0.90-1.00 |
| repetitive | 0.74-0.91 | 0.87-0.97 |

### What you're seeing

1. **2× on one GPU, with the same output.** A draft 13× smaller in parameters doubles single-user speed on code and structured text. On prose, where the next word is genuinely uncertain, α drops to ~0.55 and the gain to ~1.5×.
2. **The best k is 3-6, and the curve is flat near the top.** Larger k proposes more tokens per round but each extra draft is accepted with probability α^i and costs c = 0.14 of a target step. With α ≈ 0.78 (code), k = 4 and k = 8 are within 1%. With α ≈ 0.55 (prose), k = 3 wins and k = 8 falls back to 1.13×. A good default: k = 4, or let it adapt (point 6).
3. **α is a property of the pair *and the text*, and it's roughly constant across k.** The implied per-position α barely moves with k: code 0.76-0.80 (greedy), repetitive 0.77-0.80, prose 0.50-0.60. That's what the independence assumption in section 1 says. Prose rises slightly at larger k, which would fit mildly streaky acceptance (easy stretches accepting long runs), but the effect is small and these are single runs, so the data don't prove it. The column `accepted / drafted` in speed.md is **not** α: it falls with k by construction (it equals (tokens per forward − 1) ÷ k). The first full run plugged that column into the formula, which under-predicted badly at large k (code, k = 4: 1.40× "predicted" vs 2.01× measured). With the right α, the model explains 87-100% of the measured speed-up. run.py now records the per-position acceptance directly.
4. **What the model leaves out is a fixed cost per round.** Measured ÷ predicted rises steadily with k (0.89 at k = 1, 0.92, 0.94, 0.95, 0.96, 0.97 at k = 8): something costs the same per round whatever its size. At code, k = 1: 145 rounds in 13.49 s is 93 ms per round, against 85.6 ms modelled, about 7 ms extra. Likely Python bookkeeping, a GPU→CPU sync per round to read the target's choices, and the prompt prefill (inside this timer, outside the baseline's). Fewer, longer rounds amortize it: one more reason not to pick k = 1.
5. **n-gram lookup helps only when the answer is already in the context.** On the config rewrite it reaches 1.48× (and still rising at k = 8, because its drafts cost nothing). On code written from scratch it's 1.11-1.16×, and on a story it's 0.99×: it almost never finds a match, so it costs a little and gains nothing. Even on the "repetitive" prompt only 14-44% of n-gram drafts are accepted: the copied lines have one changed number each (the port), and each change breaks the copied run. A draft model, which predicts instead of copying, gets α ≈ 0.78 there.
6. **Sampling at t = 0.8 behaves like greedy.** The p/q rule accepts about as often as argmax matching: implied α within ±0.05 of greedy in 13 of 18 (prompt, k) pairs, at most 0.12 off in the rest. The two big outliers (2.27× code and 2.61× repetitive, both at k = 6) are single runs of sampled text: each run writes a *different* 256-token continuation, and some are easier to predict than others. Treat sampling numbers as ±0.2× noise; repeat runs with different seeds to tighten them.
7. **A draft 13× smaller is only 7× cheaper per step.** Per token, Qwen3-8B reads 15.1 GB in 77 ms (80% of the bandwidth bound with the KV cache). Qwen3-0.6B reads 1.2 GB in 10.8 ms: only 45% of its bound (4.9 ms). Two reasons: 28 layers of small matmuls can't keep enough bytes in flight, and its `lm_head` over the same 151,936-token vocabulary is 0.31 GB, a quarter of the model, read in full every step. That's why EAGLE-style heads (section 5), which reuse the target's work, win.

## 5. Beyond a separate draft model: EAGLE and MTP

A separate small model has two problems: it must share the target's tokenizer, and it only sees *text*, so it doesn't know what the target was "thinking".

- **EAGLE** (Li et al. 2024, EAGLE-2/-3 after): a single small transformer layer trained to predict the target's next **hidden state** from its current one plus the token. It reuses the target's embedding and `lm_head`, so it's tiny, and because it sees the target's features it's accepted far more often than a separate 0.6B model. EAGLE-2 proposes a **tree** of candidates (several branches per position) and verifies the whole tree in one forward with a tree-shaped attention mask, which raises the expected accepted length further.
- **MTP (multi-token prediction)**: the model is *trained* with extra heads that predict tokens 2, 3, … ahead (DeepSeek-V3, Qwen3-Next and others ship them). At inference those heads are a free built-in draft.
- **Medusa**: several extra `lm_head`s on the last hidden state, one per future position; simpler than EAGLE, lower acceptance.

In vLLM all of these are one setting:

```python
LLM(model="Qwen/Qwen3-8B",
    speculative_config={"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 3})
# {"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 4}                  separate draft model
# {"method": "eagle3", "model": "<an EAGLE-3 head for this model>", "num_speculative_tokens": 4}
# models that ship MTP heads use a model-specific method name (e.g. "qwen3_next_mtp"); see vLLM's docs
```

## Go deeper

- **Batching changes the maths.** With 32 users the target is no longer purely memory-bound (lesson 26), verifying k + 1 tokens per user is no longer free, and rejected drafts waste real compute. Engines reduce k or switch speculation off as the batch grows.
- **Self-speculation:** use the target's own first N layers (plus its `lm_head`) as the draft, with no extra weights. Our 8-layer copy in check.py is the crude version: 1% acceptance without training. LayerSkip trains the model so early exits are good guesses.
- **Make the draft cheaper:** quantize the draft (lessons 17-20) or the target. A 4-bit draft at 0.4 GB makes c tiny, and a few points of draft quality only lower α, never the output.
- **Papers:** Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding" (2023); Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (2023); Li et al., "EAGLE" (2024).
