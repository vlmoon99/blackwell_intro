"""Lesson 32: win back what NVFP4 W4A4 costs, by training through the rounding.

Every linear in the decoder becomes  y = fq(x) · fq(W + s·B·A)ᵀ :
  - W is the frozen BF16 weight, B·A a LoRA update (rank r, B starts at 0, so step 0 = plain NVFP4),
  - fq is fake NVFP4 (lesson 31) on the weight *and* the activations, the same rounding a W4A4 checkpoint has,
  - the backward pass is straight-through: gradients flow as if fq weren't there (lesson 31, nvfp4-fwd).
Two losses on the same data:
  qat      cross-entropy on the next token (what pretraining used)
  distill  KL(BF16 model || quantized student) over the full vocabulary, the exact quantity lessons 19-20 measure.
           The teacher is the same weights with fq and LoRA switched off: no second copy of the model.
After training, W + s·B·A is merged into plain BF16 weights and saved; quantize.sh turns it into a real
NVFP4 checkpoint with the same llm-compressor recipe as lesson 18, so the comparison is fair.

    uv run -q --with transformers --with safetensors lessons/32-qat-distillation/qat.py --mode distill
    uv run -q --with transformers --with safetensors lessons/32-qat-distillation/qat.py --mode qat --model Qwen/Qwen3-0.6B --steps 5 --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "lessons/31-low-precision-training"))
sys.path.insert(0, str(ROOT / "lessons/20-own-recipe"))
from lowp import _fq  # noqa: E402  (lesson 31: compiled fake NVFP4)
from sensitivity import kl, logprobs, token_sets  # noqa: E402  (lesson 20: exact KL on held-out wikitext)
from data import tokens  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

RES = HERE / "results"
dev = "cuda"


class Switch:
    quant = True    # fake NVFP4 on weights and activations
    lora = True     # add s·B·A


class QATLinear(nn.Module):
    def __init__(self, lin: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.weight = lin.weight
        self.weight.requires_grad_(False)
        out_f, in_f = lin.weight.shape
        self.A = nn.Parameter(torch.randn(r, in_f, device=lin.weight.device) / math.sqrt(in_f))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=lin.weight.device))
        self.s = alpha / r

    def merged(self) -> torch.Tensor:
        return (self.weight.float() + self.s * (self.B.float() @ self.A.float())).to(self.weight.dtype)

    def forward(self, x):
        w = self.weight
        if Switch.lora:
            w = self.merged()                               # same arithmetic as the export, so merging is exact
        if Switch.quant:
            w = w + (_fq(w.detach()) - w).detach()          # straight-through: value of fq(w), gradient of w
            x = x + (_fq(x.detach()) - x).detach()
        return F.linear(x, w)


def wrap(model, r, alpha) -> list[QATLinear]:
    mods = []
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    q = QATLinear(child, r, alpha)
                    setattr(parent, name, q)
                    mods.append(q)
    return mods


def unwrap(model):
    """Replace every QATLinear by a plain nn.Linear holding W + s·B·A (BF16)."""
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, QATLinear):
                    lin = nn.Linear(child.weight.shape[1], child.weight.shape[0], bias=False,
                                    device=child.weight.device, dtype=child.weight.dtype)
                    lin.weight.data.copy_(child.merged())
                    setattr(parent, name, lin)


def kl_to_teacher(student_logits, teacher_logits):
    """Mean over tokens of KL(P_teacher || Q_student), full vocabulary, in FP32."""
    lp = F.log_softmax(teacher_logits.float(), -1)
    lq = F.log_softmax(student_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).mean()


@torch.no_grad()
def held_out(model, sets, refs, val_rows):
    """Exact KL vs BF16 on lesson 20's 'check' tokens (wikitext) and next-token loss on held-out C4."""
    model.eval()
    k = kl(model, sets["check"], refs["check"])
    ce = []
    for i in range(0, len(val_rows), 4):
        x = val_rows[i:i + 4]
        ce.append(F.cross_entropy(model(x).logits[:, :-1].float().flatten(0, 1), x[:, 1:].flatten()).item())
    model.train()
    return k, float(np.mean(ce))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["qat", "distill"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)            # rows of 1024 tokens per step
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="no checkpoint saved, results to results/smoke_*")
    a = ap.parse_args()
    short = a.model.split("/")[-1].lower()
    tag = f"{short}-{a.mode}" + ("-smoke" if a.smoke else "")
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
    sets = token_sets(tok)
    if a.smoke:
        sets = {k: v[:2] for k, v in sets.items()}
    Switch.quant = Switch.lora = False
    refs = {k: logprobs(model, v) for k, v in sets.items()}                 # BF16 reference distributions
    mods = wrap(model, a.rank, a.alpha)
    rows = torch.from_numpy(tokens(a.model).astype(np.int64))
    val_rows, train_rows = rows[-64:].to(dev), rows[:-64]
    if a.smoke:
        val_rows = val_rows[:4]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()                                       # from_pretrained returns eval mode: checkpointing would be off

    hist = []

    def log_eval(step):
        Switch.quant, Switch.lora = True, True
        k, ce = held_out(model, sets, refs, val_rows)
        Switch.quant, Switch.lora = False, False
        _, ce_bf16 = held_out(model, sets, refs, val_rows) if step == 0 else (None, hist[0]["C4 loss BF16"])
        hist.append({"step": step, "tokens M": step * a.batch * 1024 / 1e6, "KL vs BF16 (wikitext, W4A4 fake)": k,
                     "C4 loss W4A4 fake": ce, "C4 loss BF16": ce_bf16})
        print(hist[-1], flush=True)

    log_eval(0)                                         # B = 0: exactly plain NVFP4 round-to-nearest
    params = [p for m in mods for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    t0, order = time.time(), torch.randperm(len(train_rows))
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = order[(step - 1) * a.batch:(step) * a.batch]
        x = train_rows[idx].to(dev)
        if a.mode == "distill":
            with torch.no_grad():
                Switch.quant, Switch.lora = False, False
                teacher = model(x).logits
        Switch.quant, Switch.lora = True, True
        logits = model(x).logits
        if a.mode == "qat":
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), x[:, 1:].flatten())
        else:
            loss = kl_to_teacher(logits, teacher)
            del teacher
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            el = time.time() - t0
            print(f"{tag} step {step} loss {loss.item():.4f} lr {lr:.2e} "
                  f"{step * a.batch * 1024 / el:.0f} tok/s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            log_eval(step)
    train_s = time.time() - t0

    # merge check: wrapper with LoRA (no fq) == the merged nn.Linear model
    Switch.quant, Switch.lora = False, True
    model.eval()
    with torch.no_grad():
        probe = sets["check"][:1]
        before = model(probe).logits.float()
        unwrap(model)
        after = model(probe).logits.float()
    merge_diff = (before - after).abs().max().item()

    res = {"tag": tag, "model": a.model, "mode": a.mode, "steps": a.steps, "tokens M": a.steps * a.batch * 1024 / 1e6,
           "rank": a.rank, "alpha": a.alpha, "lr": a.lr, "train s": round(train_s, 1),
           "tokens/s": a.steps * a.batch * 1024 / train_s, "peak memory GB": torch.cuda.max_memory_allocated() / 1e9,
           "merge max |logit diff|": merge_diff, "history": hist}
    RES.mkdir(exist_ok=True)
    (RES / f"{'smoke_' if a.smoke else ''}train_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=1))
    if not a.smoke:
        out = ROOT / "models" / f"{short}-{a.mode}-merged"
        model.config.use_cache = True
        model.save_pretrained(out)
        tok.save_pretrained(out)
        print("saved", out)


if __name__ == "__main__":
    main()
