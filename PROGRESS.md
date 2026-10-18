# Progress

Where the series stands, and how to pick it up again after a break. Updated after every batch of lessons.

**Last update:** 2026-10-18 · **Done:** lessons 00-13 (14 of 39) · **Next:** lesson 14, then Part 7 (15-22)

## Status

| Part | Lessons | Status |
|---|---|---|
| 1 · The hardware | 00-02 | ✅ done |
| 2 · Matmul from PyTorch | 03-05 | ✅ done |
| 3 · Math toolkit | 06 | ✅ done |
| 4 · Triton | 07-09 | ✅ done |
| 5 · CUDA C++ | 10-13 | ✅ done (one manual step open, see below) |
| 6 · Business | 14 | ⏳ next |
| 7 · Quantization | 15-22 | ⏳ |
| 8 · Custom inference | 23-27 | ⏳ |
| 9 · Training and fine-tuning | 28-33 | ⏳ |
| 10 · Beyond LLMs | 34 | ⏳ |
| 11 · Two Sparks | 35-38 | ⏳ needs the second Spark on and the CX7 link up |

The full list with titles is in [README.md](README.md); the reasoning behind it is in [PLAN.md](PLAN.md).

## Open items

- [ ] **Lesson 13 Nsight Compute numbers.** `ncu` needs root on this machine. Run:
  `uv run -q lessons/13-cutlass-and-profiling/run.py && sudo lessons/13-cutlass-and-profiling/profile.sh`
  then fill the table marked "run profile.sh to fill" in lesson 13's README.
- [ ] Optional: refresh the lesson 02-05 results with a newer run (a re-run on 2026-10-18 measured 265 GB/s and NVFP4 324 TFLOPS, higher than the committed 217 / 296).

## Next batch (planned)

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
- Short benchmark trials are noisy. Pick configs with ~1 s trials, as lesson 13 does.
