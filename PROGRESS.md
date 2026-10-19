# Progress

Where the series stands, and how to pick it up again after a break. Updated after every batch of lessons.

**Last update:** 2026-10-19 · **Done:** all 39 lessons (00-38), with the open items below

## Status

| Part | Lessons | Status |
|---|---|---|
| 1 · The hardware | 00-02 | ✅ done |
| 2 · Matmul from PyTorch | 03-05 | ✅ done |
| 3 · Math toolkit | 06 | ✅ done |
| 4 · Triton | 07-09 | ✅ done |
| 5 · CUDA C++ | 10-13 | ✅ done (one manual step open, see below) |
| 6 · Business | 14 | ✅ done |
| 7 · Quantization | 15-22 | ✅ done |
| 8 · Custom inference | 23-27 | ✅ done |
| 9 · Training and fine-tuning | 28-33 | ✅ done |
| 10 · Beyond LLMs | 34 | ✅ done |
| 11 · Two Sparks | 35-38 | ✅ done (some two-node configs failed to start, see open items) |

The full list with titles is in [README.md](README.md); the reasoning behind it is in [PLAN.md](PLAN.md).

## Open items

- [x] **Two-Spark NCCL start-up failures** (lessons 35-38): fixed 2026-10-19. Spark-1 lacked `kho=off` (`nvidia-spark-grub-kho`); after install + reboot, MoE TP=2, MoE PP=2 and large-GPT DDP all started first try and are measured.
- [x] **Own-recipe quant of the 35B MoE** (lesson 38): done, section 3.
- [x] **Lesson 20's `own-imatrix-a16`**: `norm: 2` in llm-compressor's imatrix_mse is the trigger; `norm: 3` works (KL 0.060).


## Changelog / how to resume

2026-10-19 evening: extra 38-middle-recipe section 6 (`lm_head` FP8) measured: KL 0.032 at 74 tok/s, the best balance.

2026-10-19 evening: extra 38-middle-recipe section 5 (`lm_head` NVFP4) measured: same speed and drift as NVIDIA's checkpoint.

2026-10-19 afternoon: extra 38-middle-recipe measured and written up; lesson 38 section 3 corrected (Marlin is not the difference, the bytes are).

### 2026-10-19, written before a power cut

Done and pushed today:
- Spark-1 got `kho=off` (`nvidia-spark-grub-kho`); the two-Spark NCCL ENOMEM is gone. Lessons 36-37 now have MoE TP=2/PP=2 and large-GPT DDP numbers.
- Lesson 02-17 re-run results committed; every README re-numbered to them. Lesson 13 Nsight Compute table complete.
- GLM-5.3-Flash weights deleted on both Sparks (not needed; the Sparks are cloud-only). Spark-1 disk: ~300 GB free.

**Lesson 38 own-recipe quant, done (README section 3):** ours (experts NVFP4 W4A16, attention BF16) drifts 37% less from the BF16 original than NVIDIA's (KL 0.025 vs 0.041, top-1 93% vs 90%), same GSM8K/MMLU within noise, but half the single-user speed (39.6 vs 77.8 tok/s). Middle recipe done (extras/38-middle-recipe): attention FP8 → KL 0.030, 61.2 tok/s (1 user), 520 tok/s (32 users). The Marlin guess was wrong: vLLM uses Marlin for all three checkpoints, NVIDIA's included; the per-token weight bytes (attention + `lm_head`) explain the speed gap. Middle + `lm_head` NVFP4 done (extras/38-middle-recipe section 5): 79.3 tok/s, KL 0.040 = NVIDIA's speed and drift; the 4-bit `lm_head` is NVIDIA's extra drift, FP8 KV adds ~0. `lm_head` FP8 done (section 6): KL 0.032, 74.4 tok/s, 526 tok/s at 32 users = the sweet spot; 4 bits are what hurt `lm_head`, FP8 costs it no more per GB than attention. The loader fix is `load_lean()` in quantize_own.py. The BF16 copy on Spark-1 was deleted afterwards (Spark-2 keeps it; rsync back over the link for `bf16-tp2`).

**Lesson 20 E, done:** `norm: 2` is the trigger (KL 2.10). The same recipe with the default `norm: 3` gives KL 0.060 (baseline 0.064). Why squared error breaks inside llm-compressor's search is still open (optional).

## Last batch

2026-10-18/19, overnight on both Sparks: lessons 14-38 written, measured, committed.

## Planned

1. **14 · Why NVIDIA is so expensive**: built on the measured numbers (FLOPs per watt, per dollar, the FP4 ceiling from lesson 13).
2. **15-22 · Quantization**: formats by hand → bytes vs tokens/s → ModelOpt → llm-compressor + GPTQ → eval harness (KL vs BF16, perplexity, tasks, speed) → own recipe → shootout → (optional) publish.
   - Learning model: Qwen3-8B. Tools run in Docker containers (they pin their own PyTorch).
   - Model weights go in `models/` (gitignored), never in git.

## How each lesson is made

1. Write the README and scripts; check correctness against a reference before timing anything.
2. Run on an **idle GPU** (`nvidia-smi --query-compute-apps=pid,process_name --format=csv` should be empty); other GPU programs distort the timings 2-3×.
3. Copy the measured numbers into the README; every number is measured unless marked as spec.
4. One commit per lesson, then push.

## Resume after a break

```bash
cd ~/blackwell_intro
git pull                      # get the latest
git log --oneline | head      # last finished lesson
cat PROGRESS.md               # this file: what's next
uv sync                       # restore the environment if needed
```

## Gotchas found so far

- Compile block-scaled FP4 code with `-gencode arch=compute_121a,code=sm_121a`. `-arch=sm_121a` also emits generic PTX, which rejects the instruction.
- GB10 (`sm_121`) has warp-level `mma.sync` tensor cores like consumer Blackwell. It has no `tcgen05`, TMEM or `wgmma`.
- PyTorch refuses MXFP4 on GB10, but Triton `tl.dot_scaled` and hand-written CUDA run it natively.
- vLLM refuses ModelOpt's `NVFP4_AWQ` export (`o_proj.pre_quant_scale`); lesson 17's `fold_awq.py` makes a loadable copy.
- vLLM's top-20 logprobs can miss all MMLU answer letters; the harness uses top-100 and counts a miss as wrong.
- vLLM 0.23 refuses MXFP4 dense layers on GB10 (FlashInfer `cute-dsl` backend, capability 121), although the hardware runs MXFP4 (lessons 09, 13).
- A CUDA graph stores raw addresses: keep every tensor it reads alive (lesson 23's bug).
- `from_pretrained` returns eval mode: gradient checkpointing does nothing until `model.train()` (lesson 29).
- Short benchmark trials are noisy. Pick configs with ~1 s trials, as lesson 13 does.
