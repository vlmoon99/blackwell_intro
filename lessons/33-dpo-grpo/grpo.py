"""Lesson 33 · GRPO: reinforcement learning with a reward you can check (GSM8K: is the final number right?).

    python3 lessons/33-dpo-grpo/grpo.py              # Qwen3-0.6B, 80 steps x 8 questions x 8 samples, ~61 min (bi-ft, run.sh)
    python3 lessons/33-dpo-grpo/grpo.py --smoke      # 2 tiny steps, nothing kept

Per step (Shao et al., 2024, DeepSeekMath):
  1. sample G answers for each of P questions from the current policy (temperature 1)
  2. reward r = 1 if the line '#### <number>' holds the right number, else 0
  3. advantage A = (r - mean of its group) / std of its group      (no value network: the group is the baseline)
  4. loss per token = -min(ρ·A, clip(ρ, 1±ε)·A) + β·KL3(π || π_ref),  ρ = π(token) / π_old(token)
     KL3 = exp(ref - logp) - (ref - logp) - 1, an unbiased, always-positive estimate of the KL to the reference
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from rl_common import (GSM8K_TEST, GSM_SUFFIX, RES, generate, gsm_gold, gsm_lenient, gsm_strict, load,  # noqa: E402
                       load_json, response_logprobs, sequence_kl)

sys.path.insert(0, str(RES.parents[2]))
from common.bench import save_table  # noqa: E402


def score(tok, rollouts, golds):
    out = []
    for (p, a), g in zip(rollouts, golds):
        text = tok.decode(a, skip_special_tokens=True)
        s, l = gsm_strict(text), gsm_lenient(text)
        out.append({"strict": float(s is not None and abs(s - g) < 1e-6),
                    "lenient": float(l is not None and abs(l - g) < 1e-6),
                    "tokens": len(a), "markers": text.count("####"), "text": text})
    return out


def evaluate(model, tok, qs, max_new, adapter=True):
    prompts = [q["question"] + GSM_SUFFIX for q in qs]
    if adapter:
        gen = generate(model, tok, prompts, max_new=max_new, batch=64)
    else:
        with model.disable_adapter():
            gen = generate(model, tok, prompts, max_new=max_new, batch=64)
    sc = score(tok, gen, [gsm_gold(q["answer"]) for q in qs])
    return gen, {"accuracy (strict '####')": statistics.mean(x["strict"] for x in sc),
                 "accuracy (lenient, lesson 19)": statistics.mean(x["lenient"] for x in sc),
                 "mean answer tokens": statistics.mean(x["tokens"] for x in sc),
                 f"answers cut at {max_new}": sum(x["tokens"] >= max_new for x in sc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--mu", type=int, default=2, help="optimizer steps per batch of rollouts")
    ap.add_argument("--eval-n", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.prompts, a.group, a.max_new, a.eval_n = 2, 2, 4, 64, 8
    tag = "_smoke" if a.smoke else ""
    torch.manual_seed(0)
    rng = random.Random(0)
    train = load_json("gsm8k_train.json")
    test = json.loads(GSM8K_TEST.read_text())[: a.eval_n]
    tok, model = load(a.model)

    _, before = evaluate(model, tok, test, 400, adapter=False)
    print("before", before, flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    log, hacks, t0 = [], [], time.time()
    for step in range(a.steps):
        qs = rng.sample(train, a.prompts)
        t_gen = time.time()
        rolls = generate(model, tok, [q["question"] + GSM_SUFFIX for q in qs], max_new=a.max_new,
                         temperature=1.0, n=a.group, batch=a.prompts * a.group)
        t_gen = time.time() - t_gen
        sc = score(tok, rolls, [gsm_gold(q["answer"]) for q in qs for _ in range(a.group)])
        r = torch.tensor([x["strict"] for x in sc]).view(a.prompts, a.group)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).flatten()
        keep = [i for i in range(len(rolls)) if adv[i] != 0 and len(rolls[i][1]) > 0]   # all-equal groups: no signal

        with torch.no_grad():
            old = response_logprobs(model, [rolls[i] for i in keep])
            with model.disable_adapter():
                ref = response_logprobs(model, [rolls[i] for i in keep])
        kl3s = []
        for _ in range(a.mu):
            for j, i in enumerate(keep):
                lp = response_logprobs(model, [rolls[i]])[0]
                ratio = torch.exp(lp - old[j])
                A = adv[i].item()
                pg = -torch.minimum(ratio * A, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * A)
                d = ref[j] - lp
                kl3 = torch.exp(d) - d - 1
                ((pg + a.beta * kl3).mean() / len(rolls)).backward()
                kl3s.append(kl3.mean().item())
            if keep:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            opt.zero_grad(set_to_none=True)

        for x in sc:   # right number, but not in the form the reward checks (or more than one '####')
            if (x["lenient"] and not x["strict"]) or x["markers"] > 1:
                hacks.append({"step": step + 1, "strict": x["strict"], "lenient": x["lenient"],
                              "markers": x["markers"], "text": x["text"][-400:]})
        log.append({"step": step + 1, "reward (strict)": r.mean().item(),
                    "lenient-only correct": statistics.mean(x["lenient"] - x["strict"] for x in sc),
                    "groups with signal": (r.std(1) > 0).float().mean().item(),
                    "mean tokens": statistics.mean(x["tokens"] for x in sc),
                    "cut at max": statistics.mean(x["tokens"] >= a.max_new for x in sc),
                    "KL3 per token": statistics.mean(kl3s) if kl3s else 0.0,
                    "generate s": round(t_gen, 1), "step s": round(time.time() - t0, 1)})
        t0 = time.time()
        print(log[-1], flush=True)

    gen, after = evaluate(model, tok, test, 400, adapter=True)
    print("after", after, flush=True)
    with torch.no_grad():
        model.eval()
        lp_pol = response_logprobs(model, gen)
        with model.disable_adapter():
            lp_ref = response_logprobs(model, gen)
        model.train()
    rows = [{"model": f"{a.model} (base)", **before, "KL to reference (nats/answer)": 0.0},
            {"model": f"after {a.steps} GRPO steps", **after, "KL to reference (nats/answer)": sequence_kl(lp_pol, lp_ref)}]
    RES.mkdir(exist_ok=True)
    save_table(rows, RES / f"grpo{tag}", f"GRPO on GSM8K: first {len(test)} test questions, greedy", floatfmt=".3f")
    (RES / f"grpo_log{tag}.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))
    (RES / f"grpo_hacks{tag}.json").write_text(json.dumps(hacks[-40:], indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    st = [x["step"] for x in log]
    smooth = lambda v, k=5: [statistics.mean(v[max(0, i - k + 1):i + 1]) for i in range(len(v))]
    ax[0].plot(st, smooth([x["reward (strict)"] for x in log]), label="reward (strict)")
    ax[0].plot(st, smooth([x["lenient-only correct"] for x in log]), label="right number, wrong format")
    ax[0].set_title("training reward (5-step mean)"); ax[0].legend(fontsize=8)
    ax[1].plot(st, smooth([x["mean tokens"] for x in log])); ax[1].set_title("mean answer tokens")
    ax[2].plot(st, smooth([x["KL3 per token" ] for x in log])); ax[2].set_title("KL to reference per token")
    for x in ax:
        x.set_xlabel("step")
    plt.tight_layout()
    plt.savefig(RES / f"grpo{tag}.png", dpi=110)


if __name__ == "__main__":
    main()
