"""Lesson 30 · Step 2: LoRA fine-tune on BANKING77 intent classification.

    uv run -q --with peft --with transformers lessons/30-lora-finetune/train.py                    # Qwen3-8B, ~45 min
    uv run -q --with peft --with transformers lessons/30-lora-finetune/train.py --smoke            # Qwen3-0.6B, 20 steps

Frozen BF16 base, LoRA rank 16 on all 7 linears of every layer, loss only on the answer tokens.
Saves the adapter to models/lora-banking77-<model>/ and the loss curves to results/.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "models" / "banking77"
RES = HERE / "results"
sys.path.insert(0, str(HERE))
from prompt import build_prompt  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, labels, ex):
    """prompt tokens (no loss) + answer tokens + <|im_end|> (loss)."""
    p = tok(build_prompt(tok, labels, ex["text"]), add_special_tokens=False)["input_ids"]
    a = tok(ex["label"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a


def batches(tok, labels, data, bs, rng):
    idx = list(range(len(data)))
    rng.shuffle(idx)
    for i in range(0, len(idx) - bs + 1, bs):
        enc = [encode(tok, labels, data[j]) for j in idx[i:i + bs]]
        T = max(len(x) for x, _ in enc)
        ids = torch.full((bs, T), tok.pad_token_id)
        lab = torch.full((bs, T), -100)
        att = torch.zeros((bs, T), dtype=torch.long)
        for k, (x, y) in enumerate(enc):
            ids[k, :len(x)], lab[k, :len(y)], att[k, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        yield ids.cuda(), lab.cuda(), att.cuda()


@torch.no_grad()
def val_loss(model, tok, labels, val, bs):
    model.eval()
    tot, n = 0.0, 0
    for ids, lab, att in batches(tok, labels, val, bs, random.Random(1)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, attention_mask=att, labels=lab)
        k = (lab[:, 1:] != -100).sum().item()
        tot, n = tot + out.loss.item() * k, n + k
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--train-n", type=int, default=3000, help="training examples (1 epoch)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--val-n", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.model, args.train_n, args.val_n, args.eval_every = "Qwen/Qwen3-0.6B", 160, 32, 10

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    labels = json.loads((DATA / "labels.json").read_text())
    train = json.loads((DATA / "train.json").read_text())[: args.train_n]
    val = json.loads((DATA / "val.json").read_text())[: args.val_n]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.train()   # from_pretrained returns eval mode; gradient checkpointing only works in train mode (lesson 29)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable {n_train / 1e6:.1f} M of {n_all / 1e9:.2f} B ({100 * n_train / n_all:.2f}%)", flush=True)

    steps = args.train_n // args.bs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))

    log = {"model": args.model, "train_n": args.train_n, "bs": args.bs, "lr": args.lr, "rank": args.rank,
           "trainable_M": n_train / 1e6, "steps": steps, "train": [], "val": []}
    v0 = val_loss(model, tok, labels, val, args.bs)
    log["val"].append([0, v0])
    print(f"step 0  val loss {v0:.4f}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0, tokens = time.time(), 0
    for step, (ids, lab, att) in enumerate(batches(tok, labels, train, args.bs, random.Random(0)), 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        tokens += att.sum().item()
        log["train"].append([step, loss.item()])
        if step % args.eval_every == 0 or step == steps:
            v = val_loss(model, tok, labels, val, args.bs)
            log["val"].append([step, v])
            el = time.time() - t0
            print(f"step {step}/{steps}  loss {loss.item():.4f}  val {v:.4f}  {tokens / el:.0f} tok/s  {el / 60:.1f} min",
                  flush=True)
    el = time.time() - t0
    log.update({"train_minutes": el / 60, "tokens": tokens, "tokens_per_s": tokens / el,
                "peak_GB": torch.cuda.max_memory_allocated() / 1e9})
    out = ROOT / "models" / (f"lora-banking77-{args.model.split('/')[-1]}" + ("-smoke" if args.smoke else ""))
    model.save_pretrained(out)
    tok.save_pretrained(out)
    if not args.smoke:
        RES.mkdir(exist_ok=True)
        (RES / "train_log.json").write_text(json.dumps(log, indent=1))
        plot(log)
    print(json.dumps({k: v for k, v in log.items() if k not in ("train", "val")}, indent=1))


def plot(log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    s, l = zip(*log["train"])
    w = 10
    sm = [sum(l[max(0, i - w + 1):i + 1]) / len(l[max(0, i - w + 1):i + 1]) for i in range(len(l))]
    ax.plot(s, l, alpha=0.25, color="tab:blue")
    ax.plot(s, sm, color="tab:blue", label="train loss (10-step mean)")
    vs, vl = zip(*log["val"])
    ax.plot(vs, vl, "o-", color="tab:orange", label="val loss (200 held-out messages)")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy on answer tokens (nats)")
    ax.set_title(f"LoRA r={log['rank']} on {log['model'].split('/')[-1]}: BANKING77")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RES / "train_loss.png", dpi=120)


if __name__ == "__main__":
    main()
