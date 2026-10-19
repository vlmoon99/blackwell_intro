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

def size_gb(name):
    f = RES / f"quant_{name}.json"
    return json.loads(f.read_text())["size_GB"] if f.exists() else None


own_gb, mid_gb, midlm_gb, midlm8_gb = size_gb("own"), size_gb("mid"), size_gb("midlm"), size_gb("midlm8")
NAME = {"8b-tp1": ("Qwen3-8B BF16", "1 Spark", 16.4),
        "bf16-tp2": ("Qwen3.6-35B-A3B BF16 (original)", "2 Sparks, TP=2", 71.9),
        "moe-tp1": ("Qwen3.6-35B-A3B NVFP4 (NVIDIA)", "1 Spark", 22.0),
        "moe-tp2": ("Qwen3.6-35B-A3B NVFP4 (NVIDIA)", "2 Sparks, TP=2", 22.0),
        "own-tp1": ("Qwen3.6-35B-A3B NVFP4 (ours)", "1 Spark", own_gb),
        "mid-tp1": ("Qwen3.6-35B-A3B NVFP4 + FP8 attention (extra)", "1 Spark", mid_gb),
        "midlm-tp1": ("Qwen3.6-35B-A3B NVFP4 + FP8 attention + NVFP4 lm_head (extra)", "1 Spark", midlm_gb),
        "midlm8-tp1": ("Qwen3.6-35B-A3B NVFP4 + FP8 attention + FP8 lm_head (extra)", "1 Spark", midlm8_gb)}


def speed(k):
    """Lesson 25's benchmark for this config: our own run if we made one, else lesson 36's."""
    for d in (RAW, SPEED):
        f = d / f"{k}.json"
        if f.exists() and "rounds" in (j := json.loads(f.read_text())):
            return j
    return None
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
    sp = speed(k)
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

# KL(P || Q) over P's top-20 tokens at every position of 16 x 1,024 wikitext tokens (eval_api.py's logprobs);
# tokens missing from Q's top 20 get Q's 20th logprob, so the KL is a slight underestimate.
def kl(ref, other):
    a, b = (json.loads((HERE / "build" / f"{k}.logprobs.json").read_text())["top20"] for k in (ref, other))
    kls, agree, n = [], 0, 0
    for sa, sb in zip(a, b):
        for pa, pb in zip(sa[1:], sb[1:]):
            floor = min(pb.values())
            kls.append(sum(math.exp(lp) * (lp - pb.get(t, floor)) for t, lp in pa.items()))
            agree += max(pa, key=pa.get) == max(pb, key=pb.get)
            n += 1
    kls.sort()
    return {"positions": n, "KL mean": statistics.mean(kls), "KL p99": kls[int(0.99 * n)],
            "top-1 agree": f"{100 * agree / n:.2f}%"}


have = {p.name.split(".")[0] for p in (HERE / "build").glob("*.logprobs.json")}
if {"moe-tp1", "moe-tp2"} <= have:
    save_table([kl("moe-tp1", "moe-tp2")], RES / "tp_kl",
               "Same NVFP4 model on one Spark vs two (TP=2): KL over the top 20 tokens", floatfmt=".5f")
rows = [{"compared with BF16": NAME[k][0] + ", " + NAME[k][1], **kl("bf16-tp2", k)}
        for k in ("moe-tp1", "own-tp1", "mid-tp1", "midlm-tp1", "midlm8-tp1") if {"bf16-tp2", k} <= have]
if rows:
    save_table(rows, RES / "vs_bf16_kl", "How far each 4-bit checkpoint drifts from the original BF16 weights "
               "(KL(BF16 || NVFP4), top 20 tokens)", floatfmt=".5f")
