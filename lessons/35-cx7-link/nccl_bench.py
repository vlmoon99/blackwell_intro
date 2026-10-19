"""Lesson 35 · Step 2: NCCL collectives between the two GPUs, one rank per Spark (runs inside the vLLM image).

Started by nccl.sh on both Sparks with RANK=0/1. Measures all_reduce, all_gather and send/recv for message
sizes from 8 B to 1 GiB, and reports algorithm bandwidth and NCCL's "bus bandwidth" (the number comparable
to the link speed):
  all_reduce: busbw = algbw · 2(n−1)/n      all_gather: busbw = algbw · (n−1)/n      send/recv: busbw = algbw
With n = 2 GPUs, an all_reduce moves each byte across the link once in each direction.
"""
import json
import os
import pathlib
import time

import torch
import torch.distributed as dist

OUT = pathlib.Path(os.environ.get("OUT", "lessons/35-cx7-link/results/raw"))
LABEL = os.environ.get("LABEL", "nccl")
SIZES = [8 << (2 * i) for i in range(15)]                     # 8 B ... 2 GiB in ×4 steps
SIZES = [s for s in SIZES if s <= 1 << 30]


def timeit(fn, nbytes):
    iters = 50 if nbytes < (1 << 20) else 20 if nbytes < (64 << 20) else 5
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main():
    dist.init_process_group("nccl")
    rank, n = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(0)
    rows = []
    for nbytes in SIZES:
        x = torch.ones(nbytes // 2, dtype=torch.bfloat16, device="cuda")
        # all_reduce in place
        t = timeit(lambda: dist.all_reduce(x), nbytes)
        rows.append({"op": "all_reduce", "bytes": nbytes, "us": t * 1e6, "algbw GB/s": nbytes / t / 1e9,
                     "busbw GB/s": nbytes / t / 1e9 * 2 * (n - 1) / n})
        # all_gather: every rank contributes nbytes / n, everyone ends with nbytes
        part = x[: x.numel() // n]
        outs = torch.empty(part.numel() * n, dtype=part.dtype, device="cuda")
        t = timeit(lambda: dist.all_gather_into_tensor(outs, part), nbytes)
        rows.append({"op": "all_gather", "bytes": nbytes, "us": t * 1e6, "algbw GB/s": nbytes / t / 1e9,
                     "busbw GB/s": nbytes / t / 1e9 * (n - 1) / n})
        # one-way send/recv, rank 0 -> rank 1 (what pipeline parallelism does between stages)
        def p2p():
            if rank == 0:
                dist.send(x, 1)
            else:
                dist.recv(x, 0)
        t = timeit(p2p, nbytes)
        rows.append({"op": "send/recv", "bytes": nbytes, "us": t * 1e6, "algbw GB/s": nbytes / t / 1e9,
                     "busbw GB/s": nbytes / t / 1e9})
        if rank == 0:
            print(rows[-3:], flush=True)
        del x, outs
    if rank == 0:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{LABEL}.json").write_text(json.dumps(rows, indent=1))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
