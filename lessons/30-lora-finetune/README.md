# 30 · LoRA fine-tune Qwen3-8B on your own data, and measure what it cost

**Goal:** a complete, honest fine-tune. Pick a task the base model is bad at, train a LoRA adapter on it, measure the gain on held-out data, and **also** measure what the model lost everywhere else, with the lesson 19 harness. Then serve the result with vLLM.

```bash
bash lessons/30-lora-finetune/run.sh --smoke     # Qwen3-0.6B plumbing check, ~5 min
bash lessons/30-lora-finetune/run.sh             # Qwen3-8B: train ~45 min, task eval ~10, merge ~5, harness ~20
```

Training and merging run in the `bi-ft` image from lesson 29 (peft on the GB10 vLLM image's PyTorch); evaluation runs in the vLLM image. Every step skips itself if its output exists, so the pipeline resumes after an interruption.

## 1. The task: BANKING77

[prepare_data.py](prepare_data.py) downloads **BANKING77** (Casanueva et al., 2020, CC-BY-4.0): 13,083 real customer-support messages, each labelled with one of **77 intents** such as `card_arrival`, `exchange_rate` or `pending_top_up`. Split: 9,493 train, 500 validation (held out from train), 3,076 test.

Why this task:
- **It's measurable.** One right answer per message; accuracy needs no judge model.
- **The base model can try, but it isn't good at it.** The labels are someone else's taxonomy: is "I was charged twice" `transaction_charged_twice` or `card_payment_not_recognised`? Without examples, a general model guesses.
- **It's the typical real-world reason to fine-tune**: a fixed output format and a domain vocabulary, not new world knowledge.

Every model sees the same prompt ([prompt.py](prompt.py)): the instruction, the comma-separated list of all 77 intents, and the message, with Qwen3's chat template and thinking off. That's ~430 tokens per example, mostly the label list.

## 2. Training

[train.py](train.py): frozen BF16 Qwen3-8B, **LoRA rank 16** (alpha 32, dropout 0.05) on all 7 linears of every layer: 43.6 M trainable parameters, 0.5% of the model (→ lesson 29). The loss counts **only the answer tokens** (the intent name + `<|im_end|>`); the prompt tokens get label −100. 3,000 examples, one epoch, batch 8, AdamW lr 2e-4 with warmup and cosine decay, gradient clipping at 1.0, gradient checkpointing on.

![loss](results/train_loss.png)

From [train_log.json](results/train_log.json): **375 steps in 46 minutes**, 1.30 M tokens at **471 tokens/s**, peak **25.6 GB** (lesson 29 measured 25.7 GB for 8B LoRA with checkpointing at a similar number of tokens per batch). Validation loss on 200 held-out messages:

| Step | 0 | 50 | 100 | 200 | 300 | 375 (end) |
|---|---|---|---|---|---|---|
| Val loss (answer tokens, nats) | 1.039 | 0.158 | 0.158 | 0.086 | 0.065 | **0.051** |

- **Most of the learning happens in the first 50 steps** (400 examples): the loss drops 6.6×, as the model learns the output format and the common intents. The next 325 steps shave it another 3×, on the hard, easily confused intents.
- Validation loss is still falling at the end, so one epoch over 3,000 examples does not overfit; more data or a second epoch might still help.
- 471 tok/s at 8B is about 23 TFLOPS of LoRA work (6N FLOPs per token with recompute): batches of 8 short, padded sequences use the GPU less well than lesson 29's 4 × 1,024 benchmark.

## 3. Results: the gain and the cost

Task accuracy, from [task_eval.json](results/task_eval.json) (all 3,076 test messages):

| | Base Qwen3-8B | After LoRA |
|---|---|---|
| **BANKING77 accuracy** | 62.4 ± 1.7% | **89.7 ± 1.1%** |
| answer is a valid intent name | 97.1% | 100.0% |
| paired, on the same messages | | **+27.3 ± 1.7 points** (888 gained, 47 lost) |

General ability, from the lesson 19 harness on the merged model ([summary.md](results/summary.md), [harness/](results/harness/)):

| | Base Qwen3-8B | After LoRA |
|---|---|---|
| KL vs base on wikitext (top-100) | 0 | 0.037 (p99 0.27), top-1 agreement 93.9% |
| perplexity, wikitext | 10.19 | 9.20 (see "Too good to be true", below) |
| GSM8K (500 questions) | 94.0 | 93.8 (paired −0.2 ± 1.8) |
| MMLU (1,140 questions, first-token metric) | 71.1 | 75.0 (paired +3.9 ± 2.0; see below) |

How each number is made:
- **Task accuracy** ([eval_task.py](eval_task.py)): one vLLM engine loads the base model with LoRA enabled and answers every test message twice, once plain and once through the adapter (`LoRARequest`, applied per request). Greedy, 48 tokens max. "Valid intent" counts answers that are exactly one of the 77 names, so you can see whether errors are wrong choices or wrong *format*.
- **General ability** (lesson 19's harness on the merged model, [harness.json](harness.json)): KL divergence vs the base model on the same 130k wikitext tokens, perplexity, GSM8K and MMLU with paired confidence intervals. KL here is "how far did fine-tuning move the model away from the original", measured exactly like quantization damage in lessons 19-21.

### What you're seeing (task)

1. **+27 points from 3,000 examples and 46 minutes.** The paired interval (± 1.7) is tiny compared with the gain. The adapter fixed 888 messages the base got wrong and broke 47 it got right.
2. **The base model's problem wasn't the format.** It already answers with a valid intent name 97% of the time; its errors are wrong *choices* among similar names. Its top confusions: `get_physical_card` → `change_pin` (32 times), `card_arrival` → `card_delivery_estimate` (29), `exchange_via_app` → `exchange_rate` (27). The 2.9% invalid answers are near-misses like `get_virtual_card` for `getting_virtual_card` (30 times). What the fine-tune taught is the *taxonomy*: where this bank draws the line between neighbouring intents.
3. **The remaining errors are mostly ambiguous messages.** After LoRA the top confusions are `compromised_card` → `card_payment_not_recognised` (9) and `card_delivery_estimate` → `card_arrival` (8). "How do I locate my card?" is labelled `card_arrival` and both models say `card_delivery_estimate`; a human might too. Some of the remaining 10% is label noise like this, so 100% is not the ceiling to aim for.

### What you're seeing (general ability)

4. **The fine-tune moved the model less than 4-bit quantization does.** KL vs the base model is 0.037, a third of NVFP4's 0.10-0.12 (lessons 19-21), with the same top token at 94% of wikitext positions. A narrow LoRA (0.5% of the parameters, 3,000 examples) is a small edit.
5. **GSM8K is unchanged** (−0.2 ± 1.8), but the answers got shorter: 111.6k generated tokens vs 135.1k, 17% fewer for the same accuracy. The "be brief" habit from training carried over to maths.

### Too good to be true: MMLU and perplexity went *up*

A banking-intent fine-tune shouldn't make the model know more history or chemistry, or predict Wikipedia better. When a number improves for no good reason, check the measurement before believing it.

**MMLU +3.9: the metric, not knowledge.** The harness scores MMLU from the *first* generated token (lesson 19). [mmlu_check.py](mmlu_check.py) looks at that token directly and also lets each model write 32 tokens ([mmlu_check.json](results/mmlu_check.json)):

| | Base | After LoRA |
|---|---|---|
| probability on A/B/C/D at the first token | 0.79 | 0.97 |
| answers that start with a letter | 79.9% | 98.1% |
| most common non-letter first tokens | "To" (88), "We" (62) | "To" (13), "Let" (7) |
| first-token accuracy (the harness metric) | 71.0% | 74.7% (paired +3.8 ± 2.0) |
| accuracy when generating 32 tokens and parsing the letter | 66.8% (14% unparsed) | 73.9% (paired +7.1 ± 2.0) |

On one question in five, the base model wants to reason first ("To find…", "We know…") despite "Answer with the letter only". Its first-token letter is then a guess squeezed out of a token it didn't want to produce, and with only 32 tokens it often hasn't reached an answer at all. The fine-tune taught "answer with the label, immediately", so the merged model commits to a letter 98% of the time. The gains sit where reasoning-first is most common: high-school maths +7, elementary maths +5, formal logic +5, statistics +5 (31 subjects up, 12 down). So the +3.9 most likely measures a format habit, not new knowledge. A fair comparison would let both models reason to the end (thinking on, or a long generation budget); that's not measured here.

**Perplexity 10.19 → 9.20: a flatter model, not a better one.** Per token, from the saved logprobs:
- The **median** token gets slightly *worse* (−0.001 nats); only 38% of tokens improve, and the top 10% of positions supply more than all of the net gain.
- The biggest gains are on wikitext-raw's formatting quirks (` @-@ `, ` @,@ ` markers, digits, `=` heading marks) and other surprising tokens. Without the `@` and `=` tokens (3.3% of the text) the gap barely changes: 10.06 → 9.15.
- The merged model is **less confident everywhere**: entropy over the top 100 rises from 1.18 to 1.31 nats, and the top token's probability falls from 0.66 to 0.63. A flatter distribution loses a little on predictable tokens and gains a lot on surprising ones, where the base model was confidently wrong.
- **Raising the base model's temperature by ~10% gives the same ~9% drop** (approximate, from the top-100 logprobs).

So the fine-tune likely made Qwen3-8B (a chat model that is over-confident on raw Wikipedia text) slightly less confident, and perplexity rewards that. It's real in the sense that the numbers are right, but it says nothing about general ability. It also shows why KL vs the original is the better yardstick for "did we damage the model": KL measures how *far* the model moved, perplexity only which direction happened to suit one dataset. The wikitext test text and BANKING77 have nothing in common, so overlap is not the explanation.

## 4. Merging and serving

A LoRA adapter is two small matrices per linear: `W' = W + (alpha / r) · B·A`. [merge.py](merge.py) checks that formula on one layer against peft's forward pass, then folds every adapter into its weight (`merge_and_unload`) and saves an ordinary BF16 checkpoint. Two ways to serve:

| | Adapter (`--enable-lora`) | Merged weights |
|---|---|---|
| Files | base model + 175 MB adapter | a full 16 GB copy |
| Speed | small extra matmul per linear | exactly the base model's speed |
| Many tasks | one base, many adapters, chosen per request | one copy per task |
| Quantize afterwards | no (adapter math stays BF16) | yes: run lessons 17-20 on the merged model |

```bash
vllm serve Qwen/Qwen3-8B --enable-lora --max-lora-rank 16 --lora-modules banking77=models/lora-banking77-Qwen3-8B
# then request "model": "banking77" for the adapter, "model": "Qwen/Qwen3-8B" for the base
```

## Go deeper

- **Less data:** retrain with `--train-n 300` and `--train-n 1000`. How many examples does this task need? (Usually far fewer than people expect.)
- **Shorter prompts:** once fine-tuned, the label list in the prompt is redundant. Train without it and the prompt drops from ~430 to ~50 tokens: 8× cheaper training and serving. But then the base model can't be compared on the same prompt.
- **Rank:** try r = 4 and r = 64. Task accuracy usually saturates early; KL vs base grows with rank and learning rate.
- **Quantize the result:** merge, then run lesson 20's recipe on the merged model and check the task accuracy survives 4 bits.
