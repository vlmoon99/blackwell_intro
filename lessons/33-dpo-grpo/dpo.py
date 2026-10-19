"""Lesson 33 · DPO: learn from "answer A is better than answer B", without a reward model.

    python3 lessons/33-dpo-grpo/dpo.py                 # Qwen3-1.7B, 2,000 pairs, ~21 min (inside bi-ft, see run.sh)
    python3 lessons/33-dpo-grpo/dpo.py --smoke         # Qwen3-0.6B, a few steps, nothing kept

Loss per pair (Rafailov et al., 2023):
    L = -log σ( β · [ (log π(y_w|x) - log π_ref(y_w|x)) - (log π(y_l|x) - log π_ref(y_l|x)) ] )
y_w = chosen, y_l = rejected, log π(y|x) = sum of the response's token log-probs.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from rl_common import RES, encode, generate, load, load_json, response_logprobs, sequence_kl  # noqa: E402

sys.path.insert(0, str(RES.parents[2]))
from common.bench import save_table  # noqa: E402


def pair_logps(model, tok, pairs, max_len):
    """Summed log-probs of chosen and rejected responses, one pair at a time."""
    out = []
    for ex in pairs:
        c = encode(tok, ex["prompt"], ex["chosen"], max_len)
        r = encode(tok, ex["prompt"], ex["rejected"], max_len)
        lc, lr = response_logprobs(model, [c, r])
        out.append((lc.sum(), lr.sum(), len(c[1]), len(r[1])))
    return out


@torch.no_grad()
def evaluate(model, tok, test, ref_cache, max_len, beta):
    """On held-out pairs: DPO reward accuracy (does the implicit reward rank chosen above rejected?), the mean
    margin, and whether the model's own per-token log-prob prefers chosen (length-fair version of 'likes it more')."""
    model.eval()
    acc, margins, prefer = [], [], []
    for (lc, lr, nc, nr), (rc, rr) in zip(pair_logps(model, tok, test, max_len), ref_cache):
        m = beta * ((lc.item() - rc) - (lr.item() - rr))
        margins.append(m)
        acc.append(m > 0)
        prefer.append(lc.item() / nc > lr.item() / nr)
    model.train()
    return {"reward accuracy": statistics.mean(acc), "mean margin": statistics.mean(margins),
            "prefers chosen (per-token log-prob)": statistics.mean(prefer)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--n-gen", type=int, default=60)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.model, a.n_gen = "Qwen/Qwen3-0.6B", 4
    train, test = load_json("dpo_train.json"), load_json("dpo_test.json")
    if a.smoke:
        train, test = train[:16], test[:8]
    tag = "_smoke" if a.smoke else ""
    torch.manual_seed(0)
    random.Random(0).shuffle(train)
    tok, model = load(a.model)

    # The data itself: is "chosen" just longer? (a shortcut DPO can learn instead of "better")
    lw = [len(x["chosen"]) for x in train]
    ll = [len(x["rejected"]) for x in train]
    data_stats = {"pairs": len(train), "chosen longer than rejected": statistics.mean(c > r for c, r in zip(lw, ll)),
                  "mean chars chosen": statistics.mean(lw), "mean chars rejected": statistics.mean(ll)}
    print(data_stats, flush=True)

    # Reference log-probs never change: compute them once, with the adapter off.
    t0 = time.time()
    with torch.no_grad(), model.disable_adapter():
        model.eval()
        ref_train = [(c.item(), r.item()) for c, r, _, _ in pair_logps(model, tok, train, a.max_len)]
        ref_test = [(c.item(), r.item()) for c, r, _, _ in pair_logps(model, tok, test, a.max_len)]
        model.train()
    t_ref = time.time() - t0

    test_prompts = [x["prompt"] for x in test[: a.n_gen]]
    with model.disable_adapter():
        base_gen = generate(model, tok, test_prompts, max_new=512)
    before = evaluate(model, tok, test, ref_test, a.max_len, a.beta)
    print("before", before, flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = len(train) // a.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    log, t0, tokens = [], time.time(), 0
    for s in range(steps):
        chunk = list(range(s * a.batch, (s + 1) * a.batch))
        losses, margins = [], []
        for i in chunk:                                           # gradient accumulation, one pair at a time
            (lc, lr, nc, nr), = pair_logps(model, tok, [train[i]], a.max_len)
            rc, rr = ref_train[i]
            z = a.beta * ((lc - rc) - (lr - rr))
            loss = -F.logsigmoid(z) / a.batch
            loss.backward()
            losses.append(loss.item() * a.batch)
            margins.append(z.item())
            tokens += nc + nr
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        log.append({"step": s + 1, "loss": statistics.mean(losses), "margin": statistics.mean(margins),
                    "train reward accuracy": statistics.mean(m > 0 for m in margins)})
        if s % 10 == 0 or s == steps - 1:
            print(log[-1], f"{tokens / (time.time() - t0):.0f} response tok/s", flush=True)
    t_train = time.time() - t0

    after = evaluate(model, tok, test, ref_test, a.max_len, a.beta)
    print("after", after, flush=True)
    tuned_gen = generate(model, tok, test_prompts, max_new=512)
    with torch.no_grad():
        model.eval()
        lp_pol = response_logprobs(model, tuned_gen)
        with model.disable_adapter():
            lp_ref = response_logprobs(model, tuned_gen)
        model.train()
    kl = sequence_kl(lp_pol, lp_ref)

    before["reward accuracy"] = None      # policy == reference: every margin is exactly 0, accuracy is undefined
    rows = [{"model": "base (reference)", **before, "mean answer tokens": statistics.mean(len(x[1]) for x in base_gen),
             "answers cut at 512": sum(len(x[1]) >= 512 for x in base_gen), "KL to reference (nats/answer)": 0.0},
            {"model": "after DPO", **after, "mean answer tokens": statistics.mean(len(x[1]) for x in tuned_gen),
             "answers cut at 512": sum(len(x[1]) >= 512 for x in tuned_gen), "KL to reference (nats/answer)": kl}]
    RES.mkdir(exist_ok=True)
    save_table(rows, RES / f"dpo{tag}", f"DPO on {a.model}: {len(test)} held-out preference pairs, {a.n_gen} generations",
               floatfmt=".3f")
    (RES / f"dpo_log{tag}.json").write_text(json.dumps(
        {"args": vars(a), "data": data_stats, "reference_seconds": round(t_ref, 1), "train_seconds": round(t_train, 1),
         "response_tokens_per_s": tokens / t_train, "log": log}, indent=1))
    with open(RES / f"dpo_samples{tag}.md", "w") as f:
        for i in range(min(3, len(test_prompts))):
            f.write(f"### Prompt\n\n{test_prompts[i][:600]}\n\n**Base**\n\n{tok.decode(base_gen[i][1], skip_special_tokens=True)}"
                    f"\n\n**After DPO**\n\n{tok.decode(tuned_gen[i][1], skip_special_tokens=True)}\n\n---\n\n")


if __name__ == "__main__":
    main()
