# 01 · What's inside GB10

**Goal:** know the parts of the chip and which of them do the work in AI.

```bash
uv run -q lessons/01-inside-gb10/inspect_gpu.py
```

Full output from our Spark: [output.txt](output.txt).

## The big picture

A DGX Spark has one package called **GB10**, which holds two chips:

```
 ┌─────────────────────────── GB10 package ───────────────────────────┐
 │  Grace CPU (Arm)                     Blackwell GPU                 │
 │  10x Cortex-X925 (fast)    NVLink    48 SMs                        │
 │  10x Cortex-A725 (eff.)  ◄──C2C──►   each SM: 128 CUDA cores       │
 │                                                 4 tensor cores      │
 │                                      24 MiB L2 cache               │
 └──────────────────────────────┬─────────────────────────────────────┘
                                │  one shared pool
                 128 GB LPDDR5x "unified memory", ~273 GB/s
```

The GPU is where all the AI maths happens. It is built from **48 SMs (Streaming Multiprocessors)**, and each SM has two kinds of maths units:

| Unit | How many | What it does | Good at |
|---|---|---|---|
| **CUDA core** | 128 per SM, 6,144 total | One multiply-add per clock on 1 number (FP32) | General code: activations, softmax, anything |
| **Tensor core** (5th gen) | 4 per SM, 192 total | A whole small **matrix** multiply per instruction | Matmul only, and much faster at low precision |

Almost all LLM time is spent in matrix multiplications. So **tensor cores are why GPUs win at AI**, and each new generation mainly makes them handle smaller number formats faster. You'll see the size of that effect in lesson 04.

## Our measured numbers

| Thing | GB10 | Why it matters |
|---|---|---|
| SMs | 48 | Each block of work (a "thread block") runs on one SM |
| Resident threads | 73,728 | The GPU hides memory waits by switching between many threads |
| Registers per SM | 256 KiB | The fastest storage. Tiled matmuls keep their partial sums here |
| Shared memory per SM | 100 KiB | A programmer-controlled cache. Used for tiling (lessons 08 and 10) |
| L2 cache | 24 MiB | Shared by all SMs |
| Max clock | 3.0 GHz (about 2.3 GHz under full matmul load) | |

## Unified memory: the special part of the Spark

On a normal PC, the GPU has its own VRAM (for example 32 GB on an RTX 5090). Data has to be copied over PCIe, and a model must fit in that VRAM.

On GB10, **the CPU and GPU share the same 128 GB**. The script proves it: a 16 GiB "GPU" tensor lowers the free memory that Linux reports by the same 16 GiB.

```
GPU says free:   48.8 GiB | Linux says MemAvailable:  111.6 GiB
after a 16 GiB GPU tensor:
GPU says free:   32.5 GiB | Linux says MemAvailable:   95.3 GiB
```

**Why the GPU reports less free memory than Linux:** the GPU counts only *truly empty* RAM (`MemFree`). Linux also counts its file cache (`MemAvailable`), which it can drop at any time. Here 65 GB was file cache. That's why model-serving setups on Spark often run `sync; echo 3 > /proc/sys/vm/drop_caches` before loading a big model.

**The trade-off:** a big pool (a 70B model at 8-bit fits) costs **slow memory**. LPDDR5x gives ~273 GB/s, while an H100's HBM3 gives 3,350 GB/s. Lesson 02 shows why that number decides how fast an LLM talks.

## GB10 is not B200: two kinds of Blackwell

"Blackwell" covers two different SM designs:

| | **Datacenter Blackwell** (B200, GB200, B300), `sm_100` | **GB10 and RTX 50xx / RTX PRO**, `sm_120` / `sm_121` |
|---|---|---|
| Tensor core instruction | `tcgen05.mma`: one thread launches a big MMA, which runs asynchronously | `mma.sync`: a warp (32 threads) runs MMAs together, like Ampere and Hopper did |
| Where results live | **TMEM**, a new 256 KB "tensor memory" per SM | Normal registers |
| Shared memory per SM | up to 228 KB | ~100 KB |
| FP4 / FP6 / block-scaled formats | ✅ | ✅ (same formats: NVFP4, MXFP4, MXFP8) |
| Typical power | ~1,000 W per GPU | ~140 W for the whole GB10 package |

**What this means in practice:** both run the same *number formats*, so a quantized NVFP4 model works on both. But **kernels hand-written for B200 (FlashInfer, CUTLASS `sm_100` examples, DeepGEMM) don't run on GB10**. Software for `sm_121` often lags behind, and you'll hit this in lessons 04, 08, 11 and 12.

## Go deeper

- **Warp:** 32 threads that execute the same instruction together. Tensor-core instructions on GB10 are *warp-level*: all 32 threads hold pieces of the matrices in their registers. Lesson 11 shows this.
- **The B200 is two chips glued together:** two dies (208 billion transistors in total) joined by a 10 TB/s link so software sees one GPU. GB10 also uses NVLink-C2C, but to join the CPU die and the GPU die. The CPU side was co-designed with MediaTek.
- **Why Grace is Arm:** NVIDIA builds its own CPU so the CPU-to-GPU link is NVLink, not PCIe. On GB200 that gives 900 GB/s between CPU and GPU, which a PCIe CPU can't match.
- **NVIDIA's DGX Spark hardware page:** https://docs.nvidia.com/dgx/dgx-spark/hardware.html
