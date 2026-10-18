"""Lesson 27 · Step 2: how much faster is speculative decoding on GB10?

    uv run -q --with safetensors --with transformers lessons/27-speculative-decoding/run.py           # ~15 min, idle GPU
    uv run -q --with safetensors --with transformers lessons/27-speculative-decoding/run.py --quick   # smoke test (0.6B)

Target Qwen3-8B, draft Qwen3-0.6B (same tokenizer). Writes results/costs.*, results/speed.*, results/speed.png.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table, time_cuda  # noqa: E402
from spec import (DEV, Qwen3, expected_speedup, make_step, ngram_greedy, plain_greedy,  # noqa: E402
                  spec_greedy, spec_sample)

RES = HERE / "results"
QUICK = "--quick" in sys.argv
TARGET, DRAFT = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B") if QUICK else ("Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B")
KS = [1, 4] if QUICK else [1, 2, 3, 4, 6, 8]
N_NEW = 32 if QUICK else 256
SUFFIX = "_quick" if QUICK else ""
PROMPTS = {
    "code": "Write a Python function that parses a CSV file into a list of dictionaries, with type hints and a docstring.\n\n```python\n",
    "prose": "Write a short story about a lighthouse keeper who finds a message in a bottle.\n\n",
    "repetitive": ("Here is a config file:\n" + "".join(f"server_{i}:\n  host: node{i}.example.com\n  port: {8000 + i}\n  enabled: true\n"
                                                      for i in range(8)) + "\nRewrite it with every port increased by 1:\n"),
}


def costs(m: Qwen3, d: Qwen3, ctx=512):
    """The cost model's inputs: target time to process a chunk of T tokens (verify), draft time per token."""
    rows = []
    g = torch.Generator(device=DEV).manual_seed(0)
    ids = torch.randint(1000, 100000, (1, ctx + 16), device=DEV, generator=g)
    c = m.new_cache(ctx + 32)
    m.forward(ids[:, :ctx], c, 0)
    base = None
    for T in [1, 2, 3, 4, 5, 7, 9]:
        t = time_cuda(lambda: m.forward(ids[:, ctx:ctx + T], c, ctx), warmup=2, iters=5 if QUICK else 15)
        base = base or t
        rows.append({"model": "target", "tokens in one forward (T)": T, "ms": t * 1e3, "× one token": t / base})
    cd = d.new_cache(ctx + 32)
    d.forward(ids[:, :ctx], cd, 0)
    step = make_step(d, cd, ctx + 32)
    td = time_cuda(lambda: step(int(ids[0, ctx]), ctx), warmup=2, iters=5 if QUICK else 30)
    rows.append({"model": "draft", "tokens in one forward (T)": 1, "ms": td * 1e3, "× one token": td / base})
    return rows, base, td


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TARGET)
    m = Qwen3.load(TARGET)
    d = Qwen3.load(DRAFT)
    if QUICK:
        d.layers = d.layers[:8]
    cost_rows, t_target, t_draft = costs(m, d)
    save_table(cost_rows, RES / f"costs{SUFFIX}", f"Cost model inputs at 512 tokens of context ({TARGET} / {DRAFT})", floatfmt=".2f")
    verify = {r["tokens in one forward (T)"]: r["× one token"] for r in cost_rows if r["model"] == "target"}
    c = t_draft / t_target

    rows = []
    for pname, text in PROMPTS.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        _, base = plain_greedy(m, ids, N_NEW)
        _, base = plain_greedy(m, ids, N_NEW)                                    # second run: warm
        base_tps = N_NEW / base.seconds
        rows.append({"prompt": pname, "method": "plain decoding", "k": 0, "acceptance": None, "per-position acceptance": None,
                     "tokens / target forward": 1.0, "tok/s": base_tps, "speed-up": 1.0, "predicted (iid model)": None})
        for warm in (lambda: spec_greedy(m, d, ids, 16, k=2), lambda: ngram_greedy(m, ids, 16, k=2),
                     lambda: spec_sample(m, d, ids, 16, k=2, t=0.8)):
            warm()                                                               # one short warm-up per method
        for k in KS:
            for method, fn in (("draft model (0.6B), greedy", lambda: spec_greedy(m, d, ids, N_NEW, k=k)),
                               ("n-gram lookup, greedy", lambda: ngram_greedy(m, ids, N_NEW, k=k)),
                               ("draft model, sampling t=0.8", lambda: spec_sample(m, d, ids, N_NEW, k=k, t=0.8))):
                out, st = fn()
                s = st.as_dict(N_NEW)
                v = verify.get(k + 1, verify[max(verify)])
                # alpha = per-position acceptance (accepted / drafted falls with k by construction: it isn't alpha)
                pred = expected_speedup(s["per-position acceptance"], k, c if "draft" in method else 0.0, v)
                rows.append({"prompt": pname, "method": method, "k": k, "acceptance": s["acceptance"],
                             "per-position acceptance": s["per-position acceptance"],
                             "tokens / target forward": s["tokens per target forward"], "tok/s": s["tok/s"],
                             "speed-up": s["tok/s"] / base_tps, "predicted (iid model)": pred})
                print(rows[-1], flush=True)
    save_table(rows, RES / f"speed{SUFFIX}", f"Speculative decoding, {TARGET} target, {N_NEW} new tokens, batch 1", floatfmt=".2f")

    fig, axes = plt.subplots(1, len(PROMPTS), figsize=(14, 4.5), sharey=True)
    for ax, pname in zip(axes, PROMPTS):
        pr = [r for r in rows if r["prompt"] == pname]
        base_tps = next(r["tok/s"] for r in pr if r["k"] == 0)
        ax.axhline(base_tps, color="gray", ls="--", label="plain decoding")
        for method in ("draft model (0.6B), greedy", "n-gram lookup, greedy", "draft model, sampling t=0.8"):
            pts = [(r["k"], r["tok/s"]) for r in pr if r["method"] == method]
            ax.plot(*zip(*pts), "o-", label=method)
        ax.set_title(pname)
        ax.set_xlabel("k (tokens proposed per round)")
    axes[0].set_ylabel("tokens / s (batch 1)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Speculative decoding on GB10: {TARGET} with {DRAFT} as draft")
    plt.tight_layout()
    plt.savefig(RES / f"speed{SUFFIX}.png", dpi=120)


if __name__ == "__main__":
    main()
