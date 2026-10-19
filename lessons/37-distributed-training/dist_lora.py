"""Lesson 37: lesson 30's LoRA fine-tune of Qwen3-8B on one Spark or two (DDP), timed for a fixed number of
steps. Runs inside the bi-ft image (lesson 29's Dockerfile), started by run.sh with torchrun.

Each GPU keeps lesson 30's batch of 8 examples; with two Sparks a step sees 16. DDP only all-reduces the
gradients of the trainable adapter (43.6 M parameters, 175 MB in FP32), not of the 8 B frozen weights.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time

import torch
import torch.distributed as dist

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
L30 = ROOT / "lessons/30-lora-finetune"
sys.path.insert(0, str(L30))
from train import DATA, TARGETS, batches  # noqa: E402

RES = HERE / "results/raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    labels = json.loads((DATA / "labels.json").read_text())
    train = json.loads((DATA / "train.json").read_text())
    train = train[rank::world]                                   # each GPU its own half of the data
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS,
                                             task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.train()
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[0])
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.0)

    it = batches(tok, labels, train, args.bs, random.Random(0))
    tokens, t0 = 0, None
    for step in range(args.warmup + args.steps):
        if step == args.warmup:
            torch.cuda.synchronize()
            if world > 1:
                dist.barrier()
            t0, tokens = time.perf_counter(), 0
        ids, lab, att = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens += att.sum().item()
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    tok_t = torch.tensor([tokens], device="cuda")
    if world > 1:
        dist.all_reduce(tok_t)
    res = {"gpus": world, "steps": args.steps, "examples per step (all GPUs)": args.bs * world,
           "step s": el / args.steps, "tokens/s (all GPUs)": tok_t.item() / el,
           "trainable M": sum(p.numel() for p in trainable) / 1e6,
           "peak GPU memory GB": torch.cuda.max_memory_allocated() / 1e9, "last loss": loss.item()}
    if rank == 0:
        RES.mkdir(parents=True, exist_ok=True)
        (RES / f"lora-8b-{world}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
