"""Lesson 37: lesson 28's tiny GPT on one GPU, or on two Sparks with DDP or FSDP (start with torchrun).

    uv run -q lessons/37-distributed-training/dist_gpt.py --size base                       # 1 Spark
    torchrun --nnodes 2 --node-rank <0|1> --nproc-per-node 1 --master-addr <Spark-1 link IP> \
        lessons/37-distributed-training/dist_gpt.py --size base --mode ddp                  # 2 Sparks (run.sh)

Weak scaling: every GPU keeps the same batch, so two Sparks process twice the tokens per step. Perfect scaling
= 2× the tokens/s of one Spark. For DDP we also time steps with gradient sync switched off (no_sync), which
isolates how long the all-reduce of the gradients adds to a step.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import sys
import time

import torch
import torch.distributed as dist

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "lessons/28-tiny-gpt"))
from model import GPT, SIZES, flops_per_token, n_params  # noqa: E402
from train import Batches  # noqa: E402

RES = HERE / "results/raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="base")
    ap.add_argument("--mode", default="single", choices=["single", "ddp", "fsdp"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    c = SIZES[args.size]
    model = GPT(c).cuda()
    params = sum(p.numel() for p in model.parameters())
    flops_tok = flops_per_token(c, n_params(model))

    if args.mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[0], gradient_as_bucket_view=True)
    elif args.mode == "fsdp":
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for b in model.blocks:
            fully_shard(b, mp_policy=mp)
        fully_shard(model, mp_policy=mp)
    fwd = model if args.no_compile else torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1,
                            fused=args.mode != "fsdp")
    data = Batches("train", args.batch, c.seq, seed=rank)

    def step(sync=True):
        x, y = data()
        # DDP all-reduces gradients during backward; no_sync() skips that (forward and backward must both be inside)
        with model.no_sync() if (args.mode == "ddp" and not sync) else contextlib.nullcontext():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = fwd(x, y)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss

    def timed(n, sync=True):
        for _ in range(args.warmup):
            step(sync)
        torch.cuda.synchronize()
        if world > 1:
            dist.barrier()
        t = time.perf_counter()
        for _ in range(n):
            loss = step(sync)
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / n, loss.item()

    torch.cuda.reset_peak_memory_stats()
    t_step, loss = timed(args.steps)
    t_nosync = timed(args.steps, sync=False)[0] if args.mode == "ddp" else None
    tok_gpu = args.batch * c.seq
    res = {"size": args.size, "mode": args.mode, "gpus": world, "params M": params / 1e6,
           "tokens per step (all GPUs)": tok_gpu * world, "step ms": t_step * 1e3,
           "step ms without grad sync": t_nosync * 1e3 if t_nosync else None,
           "tokens/s (all GPUs)": tok_gpu * world / t_step,
           "TFLOPS per GPU": flops_tok * tok_gpu / t_step / 1e12,
           "grad bytes per step (fp32)": params * 4, "peak GPU memory GB": torch.cuda.max_memory_allocated() / 1e9,
           "final loss": loss, "compiled": not args.no_compile}
    if rank == 0:
        RES.mkdir(parents=True, exist_ok=True)
        (RES / f"gpt-{args.size}-{args.mode}-{world}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
