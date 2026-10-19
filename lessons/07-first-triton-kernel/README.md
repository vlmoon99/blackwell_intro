# 07 · Your first Triton kernels

**Goal:** write three GPU kernels in Python with Triton (an add, a fused activation, a softmax), check them against PyTorch, and see that a well-written kernel runs at the memory bandwidth from lesson 02.

```bash
uv run -q lessons/07-first-triton-kernel/first_kernels.py
```

## What Triton is

Triton is a Python-like language for GPU kernels. You write a function with `@triton.jit`, Triton compiles it to PTX (NVIDIA's GPU assembly) for your exact chip, and the driver turns that into machine code. On this machine the PTX target is `sm_121a`, which is GB10.

The big difference from CUDA C++ (Part 5) is **what one piece of your code controls**:

| | CUDA C++ | Triton |
|---|---|---|
| You write code for | **one thread** (one or a few numbers) | **one program**, which handles a whole **block** of numbers (e.g. 1024) |
| Threads, warps, vector loads | you arrange them | the compiler does it |
| Shared memory, tiling | you manage it | the compiler does most of it |
| Control | total | less, but much less code |

So in Triton you think in **blocks**: "this program loads 1024 numbers, does maths on all of them at once, and stores 1024 results".

## Kernel 1: vector add

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                     # which block am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)   # the BLOCK element indices I own
    mask = offs < n                            # the last block may run past the end
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

grid = (triton.cdiv(n, BLOCK),)                # launch one program per block
add_kernel[grid](x, y, out, n, BLOCK=1024)
```

The four ideas you'll use in every Triton kernel:

- **`tl.program_id(0)`**: the index of this program in the grid.
- **`tl.arange(0, BLOCK)`**: a vector of offsets 0…BLOCK−1. Pointer + vector = a vector of addresses.
- **`mask`**: the last block usually sticks out past the end of the data. Masked lanes don't load or store. The correctness test uses n = 1,000,003 on purpose, so the mask is tested.
- **The grid**: how many programs to launch. `cdiv` is division rounded up.

`BLOCK` is a `tl.constexpr`: a compile-time constant. Triton compiles a separate version for every value you use.

## Kernel 2: fusion, the main reason to write kernels

A SwiGLU MLP (the MLP in Qwen, Llama and most current LLMs) computes `SiLU(x) · y`. In plain PyTorch that is **two kernels**:

```
F.silu(x)  -> reads x, writes a temporary t       (2 passes over memory)
t * y      -> reads t, reads y, writes out         (3 passes)
                                           total:  5 passes
```

A fused Triton kernel reads `x` and `y` once and writes `out` once: **3 passes**. On a machine that is limited by memory (06.10, lesson 02), fewer passes means proportionally less time. The prediction is 5/3 = **1.67× faster**.

```python
x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)   # maths in FP32,
y = tl.load(y_ptr + offs, mask=mask).to(tl.float32)
out = x * tl.sigmoid(x) * y
tl.store(out_ptr + offs, out.to(tl.bfloat16), mask=mask)  # storage in BF16
```

Loading BF16, computing in FP32 and storing BF16 is the standard pattern (06.07): the memory traffic stays small and the maths stays accurate.

This kernel also uses **`@triton.autotune`**: you give a list of configs (BLOCK = 512 … 8192, num_warps = 4 or 8), Triton times each one the first time it sees a new size (`key=["n"]`) and remembers the fastest.

## Kernel 3: row softmax

One program per row. The whole row fits in one block, so the max, the exponentials and the sum all happen in registers, and the row is read from memory exactly once:

```python
x = tl.load(x_ptr + row * stride + cols, mask=mask, other=-float("inf"))
x = x - tl.max(x, axis=0)                  # safe softmax (06.07)
e = tl.exp(x)
tl.store(out_ptr + row * stride + cols, e / tl.sum(e, axis=0), mask=mask)
```

Masked lanes load `-inf`, so `exp(-inf) = 0` and they don't change the sum. Subtracting the row max keeps `exp` from overflowing: a row full of `1e4` gives exactly the right answer instead of `inf/inf = NaN`.

## Results

**Correctness first** ([correctness.md](results/correctness.md)):

| Kernel | Max relative error vs PyTorch |
|---|---|
| vector add (FP32, n = 1,000,003) | 0 (bit-exact) |
| SiLU(x)·y (BF16 out) | 2.4e-3 (one BF16 rounding step, 06.07) |
| softmax 1000×3000 (FP32) | 8.6e-8 |
| softmax of rows full of 1e4 (overflow test) | 0 |

**Speed:** effective GB/s = useful bytes / time ([elementwise.md](results/elementwise.md)).

![elementwise](results/elementwise.png)

| Elements | MB moved (add) | add: Triton | add: torch | SiLU·y fused Triton | SiLU·y eager torch | SiLU·y torch.compile |
|---|---|---|---|---|---|---|
| 2^12 | 0.05 | 5.7 | 14.3 | 2.1 | 3.4 | 1.8 |
| 2^16 | 0.8 | 90 | 225 | 33 | 53 | 27 |
| 2^20 | 12.6 | **1,469** | 1,533 | 527 | 512 | 443 |
| 2^24 | 201 | 234 | 235 | 243 | 141 | 242 |
| 2^28 | 3,221 | 238 | 237 | **247** | **146** | 246 |

**Row softmax, FP32** ([softmax.md](results/softmax.md)):

| Shape | Triton | torch.softmax | torch.compile |
|---|---|---|---|
| 4096 × 256 | 931 | 1,022 | 563 |
| 4096 × 1024 | 237 | 232 | 238 |
| 4096 × 4096 | 236 | 244 | 118 |
| 4096 × 16384 | 234 | 238 | 111 |

## What you're seeing

**1. Big arrays run at memory speed, ~240 GB/s.** For large sizes, both our add and PyTorch's add sit at ~237 GB/s, close to lesson 02's copy test (245 GB/s), which also mixes reads and writes. A kernel that does almost no maths per byte can't beat the memory. Twenty lines of Triton matched NVIDIA's hand-written PyTorch kernel.

**2. Fusion gave the predicted 1.7×.** Fused SiLU·y: 247 GB/s of useful traffic. Eager PyTorch: 146 GB/s, because it really moves 5/3 as many bytes (247 / 146 = 1.69, prediction 1.67). This is the whole idea behind fused kernels in inference engines (Part 8): **on a Spark, every pass over memory you remove is time saved**. `torch.compile` gets the same result automatically, because it generates a fused Triton kernel for you.

**3. Small arrays measure launch overhead, not the GPU.** At 4,096 elements the add takes ~8.6 µs in Triton and ~3.4 µs in PyTorch. Neither is the GPU working: it is the time to launch a kernel from Python. Triton's Python launcher is a few µs slower than PyTorch's C++ one. Real engines remove this with **CUDA graphs** (record a sequence of launches once, replay it with one call), which matters a lot for decode (lesson 23).

**4. Medium arrays fit in the L2 cache.** At 2^20 elements the three arrays take 12.6 MB, less than GB10's 24 MiB L2 (lesson 01). The benchmark repeats the same call, so the data never leaves L2, and "bandwidth" jumps to ~1,500 GB/s. That's L2 speed, not DRAM. When you benchmark, use data much bigger than L2, or you measure the cache.

**5. Softmax is also at memory speed, and `torch.compile` isn't always better.** Our one-row-per-program kernel matches `torch.softmax`. At 4096 × 4096 and up, `torch.compile`'s generated kernel drops to ~115 GB/s. For long rows it picks a version that reads each row more than once. Generated code is good, not perfect, which is why it pays to know how to write the kernel yourself.

## Look inside: what Triton generated

The script saves the compiled code of `add_kernel` to [results/add_kernel.ptx](results/add_kernel.ptx) and [results/add_kernel.ttgir](results/add_kernel.ttgir):

| Registers per thread | Spilled | PTX target | `ld.global.v4` (128-bit loads) |
|---|---|---|---|
| 28 | 0 | `sm_121a` | 4 |

- **TTGIR** is Triton's GPU-level intermediate language. Its `#blocked` layout line shows how the compiler spread the 1024 elements: `sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4]`. That covers 4 × 32 × 4 = 512 elements, so each thread does it twice and handles 8 numbers as two chunks of 4 neighbours. You never wrote that.
- **PTX**: `ld.global.v4.b32` loads 4 numbers (16 bytes) in one instruction, the widest load. There are 4 of them: 2 chunks for `x` and 2 for `y`. The compiler vectorized for you, because it knows the offsets are contiguous.
- **Registers**: 28 per thread with no spills to memory. When a kernel uses too many registers, they "spill" to slow memory. You'll see that in lesson 08.

To get these yourself, keep the handle that a launch returns:

```python
k = add_kernel[grid](x, y, out, n, BLOCK=1024)
print(k.n_regs, k.n_spills)
print(k.asm["ptx"])          # also "ttir", "ttgir", "llir", "cubin"
```

Compiled kernels are cached in `~/.triton/cache/`, which is why the first run of a script is slower than the next.

## Go deeper

- **`num_warps`**: how many warps (×32 threads) run one program. More warps means more loads in flight, which matters for memory-bound kernels. The script prints the autotuner's pick for the largest size; on our run it was BLOCK = 1024 with 8 warps.
- **`num_stages`**: how many loop iterations the compiler pipelines (loads for step k+1 while computing step k). It matters for loops like the matmul in lesson 08; these kernels have no loop.
- **Why masks matter:** without the mask, the last program reads and writes past the end of the tensor. Sometimes that silently corrupts other tensors, and sometimes it crashes with an illegal-address error. Always mask.
- **Rows longer than one block:** for softmax on rows of 100k+ elements (e.g. a 150k vocabulary), one block per row stops fitting in registers. Then you loop over the row with the *online* softmax from 06.07, which is the trick FlashAttention uses (lesson 24).
- **Official tutorials** (vector add, fused softmax, matmul, layer norm, attention): https://triton-lang.org/main/getting-started/tutorials/index.html
