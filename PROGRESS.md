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

- [ ] **Two-Spark NCCL start-up failures** (lessons 35-38): some runs die with `ibv_reg_mr_iova2 failed with error Cannot allocate memory`, always on Spark-1. Not solved; because of it, MoE TP=2 speed, MoE PP=2 and large-GPT DDP have no numbers.
- [ ] **Own-recipe quant of the 35B MoE** (lesson 38 next step): needs the ~70 GB BF16 checkpoint; do it on the Spark with free disk.
- [ ] **Lesson 20's `own-imatrix-a16`** is a broken checkpoint file; root cause not confirmed (section E).

- [ ] **Lesson 13 Nsight Compute numbers.** `ncu` needs root on this machine. Run:
  `uv run -q lessons/13-cutlass-and-profiling/run.py && sudo lessons/13-cutlass-and-profiling/profile.sh`
  then fill the table marked "run profile.sh to fill" in lesson 13's README.
- [ ] Optional: refresh the lesson 02-05 results with a newer run (a re-run on 2026-10-18 measured 265 GB/s and NVFP4 324 TFLOPS, higher than the committed 217 / 296).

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
