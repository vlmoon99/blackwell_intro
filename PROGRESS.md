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
- [ ] **Own-recipe quant of the 35B MoE** (lesson 38): BF16 downloaded to both Sparks; loading OOMs, see Changelog.
- [ ] **Lesson 20's `own-imatrix-a16`** is a broken checkpoint file; located but not confirmed, see Changelog.


## Changelog / how to resume (2026-10-19, written before a power cut)

Done and pushed today:
- Spark-1 got `kho=off` (`nvidia-spark-grub-kho`); the two-Spark NCCL ENOMEM is gone. Lessons 36-37 now have MoE TP=2/PP=2 and large-GPT DDP numbers.
- Lesson 02-17 re-run results committed; every README re-numbered to them. Lesson 13 Nsight Compute table complete.
- GLM-5.3-Flash weights deleted on both Sparks (not needed; the Sparks are cloud-only). Spark-1 disk: ~300 GB free.

**In progress, lesson 38 own-recipe quant of Qwen3.6-35B-A3B** (`lessons/38-capstone/quantize_own.sh`):
- BF16 `Qwen/Qwen3.6-35B-A3B` (72 GB) is in the HF cache on **both** Sparks (complete, 26 shards).
- `quantize_own.py` now loads with `experts_implementation="eager"` (otherwise ModelOpt silently skips the 256 fused experts) and asserts the per-expert weight quantizers exist.
- **Blocker: loading OOMs on one Spark.** earlyoom killed it at 59% of loading: free memory fell to 10% (python RSS ~40 GB on top of the GPU weights). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` did not help (free memory was 33 GB at 18%), so that run was stopped. Next ideas: load with `device_map="cpu"` and move to GPU layer by layer; or disable the transformers v5 async/parallel loader (check `transformers/core_model_loading.py` for its env switch); or load shard by shard into a meta-initialized model. Watch `grep MemAvailable /proc/meminfo` and `journalctl -k | grep earlyoom`.
- Once it exists (`models/qwen3.6-35b-a3b-own-nvfp4`, built on Spark-2, rsync it to Spark-1's `models/`): `NOBENCH= bash lessons/38-capstone/run.sh bf16-tp2 own-tp1` on Spark-1, then `uv run -q lessons/38-capstone/report.py`. serve2.sh and report.py already know `bf16` and `own`; the report adds a "drift from BF16" KL table for NVIDIA's NVFP4 and ours. Then write README section 3 and remove BF16 from Spark-1 (`~/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B`) to free 72 GB.

**In progress, lesson 20 E (broken `own-imatrix-a16`)**: located (see README E: error sits on the high-activation channels of early `gate_proj`). The run testing `norm: 3` was started on Spark-1 (`bash lessons/20-own-recipe/quantize.sh imatrix-a16-norm3`) and was probably cut by the power cut: re-run it, then `uv run -q --with transformers --with safetensors lessons/20-own-recipe/check_checkpoint.py models/qwen3-8b-nvfp4a16 models/qwen3-8b-own-imatrix-a16 models/qwen3-8b-own-imatrix-a16-norm3`. KL around 0.06 means `norm: 2` is the trigger; around 2 means the A16 path is. The `bi-llmc:0.13.0` image is now on Spark-1 too.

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
