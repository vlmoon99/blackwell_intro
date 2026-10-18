"""Lesson 27 · Step 1: is speculative decoding exact?

    uv run -q --with safetensors --with transformers lessons/27-speculative-decoding/check.py     # ~2 min, small GPU use

1. The rejection-sampling rule on toy distributions: the output distribution must equal the target's.
2. The expected-tokens formula vs a simulation.
3. Greedy speculation (draft model and n-gram) vs plain greedy decoding, token by token, on a small model:
   Qwen3-0.6B as target; drafts = the same model (acceptance ~100%) and a truncated 8-layer copy (low acceptance).
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402
from spec import (DEV, Qwen3, accept_or_resample, expected_tokens, ngram_greedy, plain_greedy,  # noqa: E402
                  spec_greedy)

RES = HERE / "results"
TARGET = "Qwen/Qwen3-0.6B"


def toy_rule(n_samples=200_000, vocab=8, seed=0):
    """Draft x ~ q, accept/resample with the rule, histogram vs p. Vectorized version of accept_or_resample."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows = []
    for case in range(3):
        p = torch.rand(vocab, device=DEV, generator=g) ** 3
        q = torch.rand(vocab, device=DEV, generator=g) ** (case + 1)
        p, q = p / p.sum(), q / q.sum()
        x = torch.multinomial(q, n_samples, replacement=True, generator=g)
        u = torch.rand(n_samples, device=DEV, generator=g)
        accept = u < (p[x] / q[x]).clamp(max=1)
        r = (p - q).clamp(min=0)
        resample = torch.multinomial(r / r.sum(), n_samples, replacement=True, generator=g)
        y = torch.where(accept, x, resample)
        hist = torch.bincount(y, minlength=vocab).float() / n_samples
        tv = 0.5 * (hist - p).abs().sum().item()
        tv_q = 0.5 * (q - p).abs().sum().item()
        # what TV would pure sampling noise give? draw n samples straight from p
        hist_p = torch.bincount(torch.multinomial(p, n_samples, replacement=True, generator=g), minlength=vocab).float() / n_samples
        rows.append({"case": case, "TV(draft q, target p)": tv_q, "acceptance = 1 - TV": accept.float().mean().item(),
                     "TV(output, p)": tv, "TV(n samples of p, p) (noise level)": 0.5 * (hist_p - p).abs().sum().item()})
        print(rows[-1])
    # and the single-step function used by the engine gives the same answer
    one = [accept_or_resample(p, q, int(torch.multinomial(q, 1, generator=g)), g)[1] for _ in range(20_000)]
    hist1 = np.bincount(one, minlength=vocab) / len(one)
    rows.append({"case": "engine function, 20k samples", "TV(draft q, target p)": tv_q, "acceptance = 1 - TV": None,
                 "TV(output, p)": 0.5 * np.abs(hist1 - p.cpu().numpy()).sum(), "TV(n samples of p, p) (noise level)": None})
    print(rows[-1])
    return rows


def formula_rows(trials=200_000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for alpha in (0.5, 0.7, 0.9):
        for k in (1, 4, 8):
            acc = rng.random((trials, k)) < alpha
            n = np.where(acc.all(1), k, acc.argmin(1))           # leading accepted drafts
            rows.append({"alpha": alpha, "k": k, "simulated tokens / round": float((n + 1).mean()),
                         "formula (1-a^(k+1))/(1-a)": expected_tokens(alpha, k)})
    return rows


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def tie_gap(m, prompt, out, i):
    """Target's top-2 logit gap at the position where two runs first disagree (small = a near-tie)."""
    ids = torch.tensor([prompt + out[:i]], device=DEV)
    top = m.forward(ids, last_only=True)[0, -1].topk(2).values
    return (top[0] - top[1]).item()


def self_consistency(m, prompt, out):
    """Exactness without depending on BF16 ties: is every output token the target's argmax given the tokens
    before it? One no-cache forward over prompt + out. Mismatches at near-ties (top-2 gap < 0.5) are rounding."""
    logits = m.forward(torch.tensor([prompt + out], device=DEV))[0, len(prompt) - 1:-1]
    top2 = logits.topk(2, -1)
    pred = top2.indices[:, 0].tolist()
    gaps = (top2.values[:, 0] - top2.values[:, 1]).tolist()
    bad = [i for i, (a, b) in enumerate(zip(pred, out)) if a != b]
    return len(out) - len(bad), sum(1 for i in bad if gaps[i] >= 0.5)


def main():
    RES.mkdir(exist_ok=True)
    toy = toy_rule()
    save_table(toy, RES / "check_rule", "Rejection-sampling rule on toy distributions (200k samples, vocab 8)", floatfmt=".4f")
    form = formula_rows()
    save_table(form, RES / "check_formula", "Expected tokens per target forward: simulation vs formula", floatfmt=".3f")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TARGET)
    m = Qwen3.load(TARGET)
    d_full = m                                             # the same model as its own draft
    d_small = Qwen3.load(TARGET)
    d_small.layers = d_small.layers[:8]                    # a crude draft: the first 8 of 28 layers
    prompts = {
        "code": "def quicksort(arr):\n    \"\"\"Sort a list with quicksort.\"\"\"\n",
        "prose": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "repetitive": "Repeat this list exactly three times:\napple, banana, cherry, dragon fruit, elderberry, fig, grape\n",
    }
    n_new, rows = 96, []
    for pname, text in prompts.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        ref, _ = plain_greedy(m, ids, n_new)
        ok, real = self_consistency(m, ids, ref)
        rows.append({"prompt": pname, "drafter": "none (plain greedy)", "tokens identical to plain greedy": "-",
                     "tokens = target's argmax given own prefix": f"{ok} / {n_new}", "mismatches with gap >= 0.5": real,
                     "top-2 logit gap at first difference": None, "acceptance": None, "tokens per target forward": 1.0})
        for label, fn in (("draft = same model", lambda: spec_greedy(m, d_full, ids, n_new, k=4)),
                          ("draft = 8-layer copy", lambda: spec_greedy(m, d_small, ids, n_new, k=4)),
                          ("n-gram (no draft)", lambda: ngram_greedy(m, ids, n_new, k=4))):
            out, st = fn()
            i = first_diff(out, ref)
            ok, real = self_consistency(m, ids, out)
            rows.append({"prompt": pname, "drafter": label, "tokens identical to plain greedy": f"{n_new if i is None else i} / {n_new}",
                         "tokens = target's argmax given own prefix": f"{ok} / {n_new}", "mismatches with gap >= 0.5": real,
                         "top-2 logit gap at first difference": None if i is None else tie_gap(m, ids, ref, i),
                         "acceptance": st.accepted / max(1, st.drafted), "tokens per target forward": n_new / st.target_fw})
            print(rows[-1], flush=True)
    save_table(rows, RES / "check_exact", f"Greedy speculation vs plain greedy, {TARGET}, k = 4, {n_new} tokens", floatfmt=".3f")


if __name__ == "__main__":
    main()
