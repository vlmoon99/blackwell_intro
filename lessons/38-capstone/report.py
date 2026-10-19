"""Lesson 38: quality (eval_api.py) + speed (lesson 36) for the capstone candidates, and the KL between the same
model served on one Spark and on two."""
import json
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW, RES = HERE / "results/raw", HERE / "results"
SPEED = ROOT / "lessons/36-parallel-inference/results/raw"
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

NAME = {"8b-tp1": ("Qwen3-8B BF16", "1 Spark", 16.4), "moe-tp1": ("Qwen3.6-35B-A3B NVFP4", "1 Spark", 22.0),
        "moe-tp2": ("Qwen3.6-35B-A3B NVFP4", "2 Sparks, TP=2", 22.0)}
q = {k: json.loads((RAW / f"{k}.quality.json").read_text()) for k in NAME if (RAW / f"{k}.quality.json").exists()}


def ci(p, n):
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)


def paired(a, b):
    d = [y - x for x, y in zip(a, b)]
    m = statistics.mean(d)
    return m, 1.96 * statistics.stdev(d) / math.sqrt(len(d))


rows = []
for k, (name, setup, gb) in NAME.items():
    if k not in q:
        continue
    r = q[k]
    sp = json.loads((SPEED / f"{k}.json").read_text()) if (SPEED / f"{k}.json").exists() else None
    by_u = {x["users"]: x for x in sp["rounds"]} if sp else {}
    row = {"model": name, "setup": setup, "weights GB": gb,
           "GSM8K": f"{100 * r['gsm8k']['accuracy']:.1f} ± {100 * ci(r['gsm8k']['accuracy'], r['gsm8k']['n']):.1f}",
           "MMLU": f"{100 * r['mmlu']['accuracy']:.1f} ± {100 * ci(r['mmlu']['accuracy'], r['mmlu']['n']):.1f}",
           "tok/s 1 user": by_u.get(1, {}).get("per-user tok/s"), "tok/s 32 users": by_u.get(32, {}).get("total tok/s")}
    if "8b-tp1" in q and k != "8b-tp1":
        for t in ("gsm8k", "mmlu"):
            m, c = paired(q["8b-tp1"][t]["correct"], r[t]["correct"])
            row[f"{t.upper()} vs 8B (paired)"] = f"{100 * m:+.1f} ± {100 * c:.1f}"
    rows.append(row)
save_table(rows, RES / "capstone", "Capstone: the biggest model, one Spark vs two, vs the 8B in BF16", floatfmt=".1f")

# KL(one Spark || two Sparks) for the same NVFP4 model, over the top-20 tokens of the one-Spark run
LP = {k: HERE / "build" / f"{k}.logprobs.json" for k in ("moe-tp1", "moe-tp2")}
if all(p.exists() for p in LP.values()):
    a, b = (json.loads(LP[k].read_text())["top20"] for k in ("moe-tp1", "moe-tp2"))
    kls, agree, n = [], 0, 0
    for sa, sb in zip(a, b):
        for pa, pb in zip(sa[1:], sb[1:]):
            floor = min(pb.values())
            kls.append(sum(math.exp(lp) * (lp - pb.get(t, floor)) for t, lp in pa.items()))
            agree += max(pa, key=pa.get) == max(pb, key=pb.get)
            n += 1
    kls.sort()
    save_table([{"positions": n, "KL mean": statistics.mean(kls), "KL p99": kls[int(0.99 * n)],
                 "top-1 agree": f"{100 * agree / n:.2f}%"}], RES / "tp_kl",
               "Same NVFP4 model on one Spark vs two (TP=2): KL over the top 20 tokens", floatfmt=".5f")
