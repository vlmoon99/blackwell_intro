# 33 · Preference and RL tuning: DPO and GRPO

**Goal:** go past "copy these answers" (supervised fine-tuning, lesson 30) to the two methods behind most modern chat and reasoning models. **DPO** learns from pairs, "answer A is better than answer B". **GRPO** learns from a reward the computer can check, here "is the final number of this maths answer right?". Both are written from scratch in plain PyTorch + LoRA, small enough to read in one sitting, on Qwen3-1.7B and Qwen3-0.6B.

```bash
uv run -q lessons/33-dpo-grpo/prepare_data.py     # once: UltraFeedback pairs + GSM8K train (~10 MB, models/rl_data/)
bash lessons/33-dpo-grpo/run.sh --smoke           # plumbing check, ~3 min
bash lessons/33-dpo-grpo/run.sh                   # DPO ~21 min + GRPO ~61 min on an idle GB10 (measured)
```

Both run in the `bi-ft` image from lesson 29 (vLLM's PyTorch + peft). GSM8K test questions come from lesson 19's data.

## 1. Three objectives, one model

All three push up the log-probability of some answers and push down others (→ 06.04, 06.06). They differ in *where the signal comes from*:

| Method | Data | Loss for one example | Needs |
|---|---|---|---|
| SFT (lesson 30) | a good answer `y` | `−log π(y \| x)` | demonstrations |
| **DPO** | a chosen `y_w` and a rejected `y_l` | `−log σ(β · [(log π(y_w) − log π_ref(y_w)) − (log π(y_l) − log π_ref(y_l))])` | preference pairs |
| **GRPO** | only the prompt `x` and a checker | `−min(ρ·A, clip(ρ, 1±ε)·A) + β·KL(π ‖ π_ref)` per token | a reward function |

`log π(y)` is the sum of the answer's token log-probs ([rl_common.py](rl_common.py) `response_logprobs`). `π_ref` is the model before tuning.

**The reference model costs no memory here.** With LoRA the base weights never change, so the reference is the same model with the adapter switched off: `with model.disable_adapter():`. Full fine-tuning would need a second 8B copy for this.

### DPO in three lines

The bracket is the **implicit reward margin**: how much more the tuned model likes the chosen answer than the reference did, minus the same for the rejected one. `log σ` turns it into a classification loss: push the margin positive. β = 0.1 sets how far the model may drift: a larger β gives a sharper sigmoid, so a small change already looks "done".

Rafailov et al. (2023) show this is exactly RLHF's objective (maximize a reward, minus β·KL to the reference) with the reward model solved away in closed form. No reward model, no sampling during training: just two forward passes per pair. [dpo.py](dpo.py)

### GRPO in four steps

[grpo.py](grpo.py), per training step:
1. **Sample** G = 8 answers for each of P = 8 questions, at temperature 1.
2. **Score** each: reward 1 if the line `#### <number>` holds the right number, else 0. No model judges anything.
3. **Advantage** `A = (r − mean of its group) / std of its group`. The group *is* the baseline, so there's no value network to train (PPO needs one). A group where all 8 answers score the same has A = 0 everywhere: nothing to learn, and it's skipped.
4. **Update** with the PPO-style clipped ratio `ρ = π(token) / π_old(token)`, twice per batch of samples (μ = 2), plus β·KL to the reference (β = 0.04) using the `k3` estimator `e^d − d − 1` with `d = log π_ref − log π`. It is always ≥ 0 and unbiased (→ 06.06).

It's reinforcement learning on what the model *itself* writes: good answers that it already produces sometimes become more likely. That's also its limit: GRPO can sharpen what the model can already do, rarely teach something it never samples.

## 2. DPO on UltraFeedback (Qwen3-1.7B)

2,000 training pairs and 300 held-out pairs from UltraFeedback (GPT-4-rated answers), keeping pairs whose ratings differ by at least 1 point. LoRA r = 16 on all linears, lr 2e-5, batch 8, one epoch.

Measured on an idle GB10, one seed ([results/dpo.md](results/dpo.md), log [results/dpo_log.json](results/dpo_log.json)). Reference log-probs: 166 s; training: 785 s (13 min) at 771 response tokens/s.

| 300 held-out pairs, 60 generations | Base (= reference) | After DPO |
|---|---|---|
| DPO reward accuracy (implicit reward ranks chosen first) | n/a (every margin is 0) | **74.3%** |
| Mean implicit reward margin (β = 0.1) | 0 | 0.91 |
| Prefers chosen by per-token log-prob | 61.7% | 64.3% |
| Mean answer tokens (greedy, ≤ 512) | 232 | 220 |
| Answers cut at 512 tokens | 16 / 60 | 14 / 60 |
| Mean log π − log π_ref per greedy answer | 0 | −0.11 nats |

Training: the loss starts at 0.693 (= log 2: margin 0, a coin flip) and averages 0.665 over the first 25 steps, 0.550 over steps 100-125 and 0.528 over the last 25. Train reward accuracy over the same windows: 64% → 74% → 75%.

### What you're seeing

1. **DPO works on held-out pairs.** The tuned model's implicit reward ranks the better answer first on 74% of pairs it never saw, against 75% on the training batches at the end: no visible overfitting after one epoch.
2. **The model's own preferences barely moved.** Measured by its average per-token log-prob, the base model already prefers the chosen answer on 61.7% of pairs; after DPO, 64.3%. That's +2.7 points on 300 pairs, inside the ±5.5-point 95% interval of a single proportion, so likely noise. The implicit reward compares *changes* against the reference, which DPO optimizes directly; the absolute preference is a harder test.
3. **No verbosity bias this time.** In the training data, chosen answers are longer 54% of the time (709 vs 611 characters on average), a mild length signal DPO could exploit. Generated answers got slightly *shorter* (232 → 220 tokens, 16 → 14 cut at 512). With β = 0.1, one epoch and LoRA, the length shortcut likely didn't have enough pull; longer training or a smaller β is where it usually shows up.
4. **The model hardly drifted.** The mean log-ratio to the reference on its own greedy answers is −0.11 nats per answer, around zero. (On *sampled* answers this number estimates the KL and can't be negative; on greedy answers it's only a rough drift indicator, and slightly negative is possible.) Compare GRPO's 10 nats below.
5. **Samples** ([results/dpo_samples.md](results/dpo_samples.md)): style changes are small and mostly in content choice, not length or format. One example: asked to write a True/False question about a film, the base model asks about the plot, the tuned one asks a more specific factual question (genre and director).

## 3. GRPO on GSM8K (Qwen3-0.6B)

80 steps × 8 questions × 8 samples = 5,120 sampled answers (≤ 320 tokens each) from GSM8K *train*; evaluated greedy on the first 300 GSM8K *test* questions before and after.

**What the base model does wrong is mostly format.** Before any training, Qwen3-0.6B often gets the number right but writes it as `#### **3**`, `#### $ \boxed{3} $` or only `\boxed{26}`. Lesson 19's lenient extractor (last number anywhere) counts those as right; the strict reward doesn't. That gap is the first thing GRPO closes.

Measured on an idle GB10, one seed, 80 steps in 55 min ([results/grpo.md](results/grpo.md), log [results/grpo_log.json](results/grpo_log.json)):

| First 300 GSM8K test questions, greedy, ≤ 400 tokens | Base Qwen3-0.6B | After 80 GRPO steps |
|---|---|---|
| Accuracy, strict (`#### <number>` line, what the reward checks) | 15.7% | **65.7%** |
| Accuracy, lenient (last number anywhere, lesson 19's rule) | 64.0% | 66.0% |
| Mean answer tokens | 229 | 243 |
| Answers cut at 400 tokens | 17 | 18 |
| Mean log π − log π_ref per greedy answer | 0 | 10.1 nats |

![grpo](results/grpo.png)

Training, averaged over windows of steps (each step = 64 sampled answers):

| Steps | Reward (strict) | Right number, wrong format | Groups with signal | Mean tokens | Cut at 320 | KL per token |
|---|---|---|---|---|---|---|
| 1-10 | 0.35 | 0.19 | 73% | 209 | 14% | 0.008 |
| 11-20 | 0.50 | 0.04 | 65% | 210 | 15% | 0.020 |
| 21-40 | 0.57 | 0.01 | 64% | 209 | 12% | 0.021 |
| 41-60 | 0.71 | 0.02 | 53% | 205 | 11% | 0.024 |
| 61-80 | 0.59 | 0.02 | 61% | 222 | 15% | 0.050 |

### What you're seeing

1. **Almost all of the gain is format, not maths.** Strict accuracy goes from 15.7% to 65.7%, but lenient accuracy (the right number written anywhere) only from 64.0% to 66.0%: +2 points on 300 questions, inside the ±5.4-point noise of one run. So the base model already solved about 64% of the problems; it just didn't write the answer the way the reward reads it. GRPO taught it the format in about 20 steps: "right number, wrong format" falls from 19% of samples to 1-2%. Whether more steps would also improve the maths is not shown by this run.
2. **The reward is honest about what it measures, and that's the catch.** A strict-format reward looked like a 4× improvement. Without the lenient column you would conclude the model got much better at arithmetic. Always score an RL'd model with a metric the reward didn't define.
3. **Groups with signal fall as the model improves** (73% → 53% by steps 41-60): when all 8 answers to a question are right, the group teaches nothing. That's why recipes filter questions by difficulty or sample more per question.
4. **Late instability, likely.** In steps 61-80 the training reward drops (0.71 → 0.59), answers get longer (205 → 222 tokens), more get cut at 320 (11% → 15%), and the KL per token doubles (0.024 → 0.050). One seed can't separate a real trend from noise, but it's the typical sign of a policy drifting from its reference faster than β = 0.04 holds it back. Stopping around step 60 would likely have been better.
5. **A small reward-hacking pattern appears late.** [results/grpo_hacks.json](results/grpo_hacks.json) keeps the last 40 flagged answers (all from steps 74-80). Most write the `####` line **two to four times**, e.g. `#### 291` and then again `**Answer:** #### 291`. One writes `#### 4.3` and later `#### 4`: two different answers. Our checker reads the first match, so repeating doesn't earn more reward, and hedging with several numbers only helps if the first one is right. But a checker that took *any* match, or the last one, would reward exactly this hedging. The model drifts toward whatever the parser forgives, likely because repeated markers never cost it anything.
6. **The model moved far from its reference:** 10.1 nats per answer on its greedy outputs, against DPO's ≈ 0. RL on its own samples changes behavior much more than one epoch of pairwise preferences.

## 4. DPO vs GRPO

| | DPO | GRPO |
|---|---|---|
| Signal | fixed pairs, collected in advance (offline) | the model's own samples, scored live (online) |
| Cost per example | 2 forward + backward | G samples (generation dominates) + G forward + backward |
| Good for | style, tone, helpfulness: things people can compare but not check | maths, code, formats: anything with a checker |
| Typical failure | learns shortcuts in the data (length) | reward hacking, collapse when groups have no signal |

Measured cost: DPO trained at 771 response tokens/s (13 min for 2,000 pairs on the 1.7B, plus 3 min for the reference log-probs). GRPO took 41 s per step on the 0.6B, **69% of it generating** the 64 samples with Hugging Face `generate` (2,262 of 3,277 s). Even with a model 3× smaller, RL took 3-4× more wall time than DPO here (55 vs 16 min).

## Go deeper

- **Faster rollouts:** GRPO here samples with Hugging Face `generate`, which is slow. Real setups (TRL, verl, OpenRLHF) generate with vLLM and sync the new weights into it every step, and that's where most engineering effort goes.
- **Variants:** Dr. GRPO (drop the std normalization and per-sequence length averaging, which bias towards short wrong answers), DAPO (clip higher, token-level loss, dynamic sampling), KTO (single thumbs-up/down labels instead of pairs), ORPO and SimPO (DPO without a reference model).
- **Thinking mode:** Qwen3 can reason in `<think>` blocks. RL on reasoning traces with long budgets (thousands of tokens) is how R1-style models are trained; the same loop with a larger `--max-new` and a bigger model is the next step.
- **Papers:** Rafailov et al., "Direct Preference Optimization" (2023); Shao et al., "DeepSeekMath" (2024, GRPO); DeepSeek-AI, "DeepSeek-R1" (2025).
