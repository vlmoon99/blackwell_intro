# 19 · An evaluation harness: is the quantized model still the same model?

**Goal:** build the one tool the rest of Part 7 depends on. It answers "how much did quantization hurt?" with numbers and error bars, not three hand-picked prompts. It measures every checkpoint four ways (KL divergence vs BF16, perplexity, two task benchmarks, speed) in one vLLM run per model. First use: the two official reference checkpoints, `Qwen/Qwen3-8B-FP8` and `nvidia/Qwen3-8B-NVFP4`.

```bash
uv run -q lessons/19-eval-harness/prepare_data.py     # once: wikitext-2, GSM8K, MMLU (~5 MB, standard library only)
hf download Qwen/Qwen3-8B-FP8 && hf download nvidia/Qwen3-8B-NVFP4
uv run -q lessons/19-eval-harness/eval.py             # all models in models.json, ~20 min on GB10
uv run -q lessons/19-eval-harness/eval.py --compare-only   # rebuild the tables from the cache
uv run -q lessons/19-eval-harness/eval.py --config lessons/19-eval-harness/smoke.json   # quick smoke test (4 sequences, 10 questions)
```

Three files: [prepare_data.py](prepare_data.py) fetches the data, [worker.py](worker.py) runs **inside** the vLLM container (one container per model, loads it once, runs every metric), [eval.py](eval.py) starts the workers and compares. Results are cached per model in `models/eval_cache/<name>/` (gitignored), so it's resumable: add a model to [models.json](models.json) and only that one runs. Lesson 21 re-runs this harness on every checkpoint from lessons 17, 18 and 20.

## 1. Four ways to measure damage

| Metric | What it measures | Data | How |
|---|---|---|---|
| **KL divergence vs BF16** | how far the model's *whole next-token distribution* moved | 128 × 1,024 tokens of wikitext-2 = 130,944 positions | top-100 `prompt_logprobs` at every position |
| **Perplexity** | how surprised it is by real text: `exp(−mean log p(actual token))` | same tokens | the logprob of the token that really came next |
| **GSM8K** | multi-step reasoning, every token generated | first 500 test questions | greedy, chat template, thinking off, answer after `####` |
| **MMLU** | knowledge, one token | 20 questions × 57 subjects = 1,140 | 0-shot, letter with the highest logprob among A/B/C/D |
| **Speed** | decode tok/s at 1 user, throughput at 8 and 32 users, time to first token | random 128-token prompts, 256 new tokens | `ignore_eos` so every run makes exactly 256 tokens |

**Why KL is the main number** (→ 06.04): it compares the quantized model with the original *at every position*, not only where an answer is graded. 130k positions make it very precise, and it catches damage before any benchmark moves:

```
KL(P_bf16 ‖ Q_quant) = Σ_v p_v · (log p_v − log q_v)     summed over the vocabulary, averaged over positions
```

vLLM returns only the top-k logprobs, so the sum runs over BF16's top-100 tokens. They cover **98.0%** of its probability mass here. When one of those tokens is missing from the quantized model's own top-100, its logprob is replaced with the model's 100th-best one (an upper bound on `q`). That happened for 0.1% (FP8) and 0.3% (NVFP4) of the mass. k = 20 gives almost the same mean (0.0149 vs 0.0163 for FP8), so k = 100 is plenty.

**Why paired differences:** GSM8K at 94% on 500 questions has a ± 2.1 point confidence interval. That's wider than most quantization effects. But both models answer the *same* questions, so we compare per question: the difference only counts questions where exactly one of the two models is right, and its interval is much tighter.

**Two sanity checks built in:**
- `bf16-repeat` runs the BF16 model a second time: KL **0.0000**, top-1 agreement **100.0%**. vLLM is deterministic here, so any KL above zero comes from quantization, not noise.
- MMLU counts a question as wrong if none of A/B/C/D is among the top-k next tokens (with k = 20, that happened for 35-54 questions and silently scored as "A"; with k = 100 it's zero).

## 2. Results

Full tables: [comparison.md](results/comparison.md), [paired.md](results/paired.md), [cost.md](results/cost.md), raw per model: `results/raw/`.

| Model | Checkpoint | KL vs BF16 | KL p99 | Top-1 agree | Perplexity | GSM8K | MMLU | Decode tok/s | Bound tok/s | tok/s @ 32 users | TTFT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 16.4 GB | ref | - | - | 10.19 | 94.0 ± 2.1 | 71.1 ± 2.6 | 14.0 | 16.2 | 398 | 84 ms |
| FP8 (Qwen) | 9.4 GB | **0.016** | 0.17 | 94.7% | 10.32 | 95.0 ± 1.9 | 70.8 ± 2.6 | 23.1 | 29.6 | 669 | 51 ms |
| NVFP4 (NVIDIA) | 6.4 GB | **0.120** | 1.28 | 86.0% | 10.50 | 93.4 ± 2.2 | 67.4 ± 2.7 | 39.5 | 47.3 | 1,100 | 35 ms |

Paired against BF16 on the same questions:

| Model | GSM8K | MMLU |
|---|---|---|
| FP8 | +1.0 ± 1.8 pts (8 lost, 13 gained) | −0.4 ± 1.1 pts (24 lost, 20 gained) |
| NVFP4 | −0.6 ± 1.8 pts (12 lost, 9 gained) | **−3.8 ± 1.8 pts** (80 lost, 37 gained) |

### What you're seeing

1. **FP8 is (almost) free.** KL 0.016 nats, the top token unchanged at 95% of positions, perplexity +1.2%, and no task difference you can measure. Half the bytes for nothing visible.
2. **NVFP4 moves the model 7× further than FP8** (KL 0.120). The top token changes at 14% of positions, and perplexity rises 3%. That's the ~10% per-weight error of lesson 15 showing up in the output.
3. **Not only the weights changed.** NVIDIA's NVFP4 checkpoint also asks for an FP8 KV cache (`kv_cache_quant_algo: FP8` in its `hf_quant_config.json`; vLLM follows it). Its numbers include that error, and the speed-up at many users partly comes from it (found in lesson 26; lesson 21 compares NVFP4 checkpoints with a BF16 KV cache).
4. **Benchmarks disagree, and both are right.** NVFP4 loses **3.8 MMLU points**, and the paired interval (± 1.8) excludes zero: a real loss. On GSM8K it's −0.6 ± 1.8: no detectable change. MMLU is one token of recalled fact, decided by small logit differences between four letters. GSM8K generates ~270 tokens of reasoning, and the model can recover from a slightly different word. Knowledge recall is usually the first thing 4-bit quantization costs.
5. **Unpaired error bars would have hidden it.** 71.1 ± 2.6 vs 67.4 ± 2.7 overlap. Paired, it's 80 questions lost against 37 gained. Always compare on the same questions.
6. **"BF16 wrong, model right" is never zero.** FP8 *gains* 13 GSM8K questions while losing 8. Quantization doesn't only remove ability; it nudges the model, and some nudges land on the right answer. That's why one prompt (lesson 17's train question) proves nothing.
7. **Speed follows bytes, now with all the costs in.** Single-user decode is 78-87% of the bandwidth bound (245 GB/s ÷ bytes read per token: all weights except the embedding table, of which one row is read). 245 GB/s is lesson 16's first measurement; against its re-run (261 GB/s) the same speeds are 73-82% of the bound. With 32 users, NVFP4 serves 1,100 tok/s, 2.8× BF16. Time to first token falls too (84 → 35 ms): the 128-token prefill is also mostly weight reading at this size.
8. **The max KL is meaningless; use p99.** FP8's single worst position has KL 34.9: a place where the two models' top-100 lists barely overlap, so the top-k approximation breaks. The 99th percentile (0.17) is the honest "bad case".

### What it costs to measure

| Step | BF16 | FP8 | NVFP4 |
|---|---|---|---|
| load + compile (s) | 128 | 98 | 66 |
| KL + perplexity, 130k positions (s) | 31 | 24 | 25 |
| GSM8K, 500 questions (s) | 123 | 96 | 54 |
| MMLU, 1,140 questions (s) | 25 | 17 | 13 |
| speed (s) | 134 | 82 | 48 |

About 5-8 minutes per model. The KL measurement, the most informative number, takes 30 seconds.

## Go deeper

- **Why not just perplexity?** It averages over the token that happened, so errors that move probability between *other* tokens are invisible. KL sees the whole distribution. Both rank these models the same way, but KL separates close recipes much better (lesson 21).
- **Thinking mode:** all tasks run with `enable_thinking=False`. With thinking on, GSM8K would generate thousands of tokens per question and take hours per model; quantization damage to long reasoning chains is a good follow-up experiment.
- **Make it bigger:** `"settings"` in [models.json](models.json) sets the sizes. The full GSM8K test (1,319) and all of MMLU (14k) shrink the intervals by ~1.6× and ~3.5×, at ~3× and ~12× the time.
- **References:** the KL-divergence approach follows llama.cpp's `perplexity --kl-divergence` and the "Accuracy is not all you need" paper (Dutta et al., 2024), which shows that matching accuracy can hide large changes in what the model answers ("flips").
