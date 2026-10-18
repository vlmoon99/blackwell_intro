"""Lesson 27 · Step 3: check the cost model against the measurements (CPU only, reads results/*.json).

    uv run -q lessons/27-speculative-decoding/analyze.py

For each draft-model row: the per-position acceptance alpha implied by the measured tokens per target forward
(solving (1 - a^(k+1)) / (1 - a) = measured), and the speed-up the cost model predicts from the measured tokens
per forward, the draft cost c and the verify cost v (results/costs.json). Writes results/analysis.*.
(The 'predicted (iid model)' column of the first full run plugged accepted / drafted in as alpha, which
under-predicts at larger k; run.py now records the per-position acceptance directly.)
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402

RES = HERE / "results"


def expected_tokens(a, k):
    return k + 1 if a >= 1 else (1 - a ** (k + 1)) / (1 - a)


def implied_alpha(tokens, k):
    lo, hi = 0.0, 0.99999
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_tokens(mid, k) < tokens else (lo, mid)
    return lo


def main():
    rows = json.loads((RES / "speed.json").read_text())
    costs = json.loads((RES / "costs.json").read_text())
    v = {r["tokens in one forward (T)"]: r["× one token"] for r in costs if r["model"] == "target"}
    c = next(r["× one token"] for r in costs if r["model"] == "draft")
    out = []
    for r in rows:
        if r["k"] == 0 or "n-gram" in r["method"]:
            continue
        k, t = r["k"], r["tokens / target forward"]
        cm = t / (k * c + v.get(k + 1, v[max(v)]))
        out.append({"prompt": r["prompt"], "method": r["method"].replace(" (0.6B)", ""), "k": k,
                    "accepted / drafted": r["acceptance"], "implied per-position alpha": implied_alpha(t, k),
                    "tokens / target forward": t, "cost-model speed-up": cm, "measured speed-up": r["speed-up"],
                    "measured / model": r["speed-up"] / cm})
    save_table(out, RES / "analysis", f"Cost model check: alpha implied by tokens per forward, c = {c:.2f}, v from costs.md",
               floatfmt=".2f")


if __name__ == "__main__":
    main()
