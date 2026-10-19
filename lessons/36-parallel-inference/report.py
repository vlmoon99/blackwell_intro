"""Lesson 36: measured 1-Spark vs 2-Spark serving, next to a napkin prediction built from lesson 35's NCCL numbers.

Napkin (decode, one step = one token for every user):
  TP=2: each GPU reads half the weights, then 2 all-reduces per layer of (hidden × users × 2 bytes)
        step_tp2 ≈ step_tp1 / 2 + 2 · layers · t_allreduce(hidden · users · 2)
  PP=2: each GPU reads half the weights, but a token passes both stages one after the other
        step_pp2 ≈ step_tp1 + t_send(hidden · users · 2)        (one user: no gain)
        with many users vLLM keeps both stages busy with different batches: throughput up to 2× TP=1
"""
import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW, RES = HERE / "results/raw", HERE / "results"
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

SHAPE = {"8b": {"hidden": 4096, "layers": 36, "name": "Qwen3-8B BF16"},
         "moe": {"hidden": 2048, "layers": 40, "name": "Qwen3.6-35B-A3B NVFP4"}}
NCCL = ROOT / "lessons/35-cx7-link/results/raw/ib2.json"


def lat_fn(op):
    """Interpolated NCCL time (µs) for a message size, log-log, from lesson 35's ib2 run."""
    pts = sorted((r["bytes"], r["us"]) for r in json.loads(NCCL.read_text()) if r["op"] == op)

    def f(b):
        b = max(b, pts[0][0])
        for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
            if b <= b1:
                w = (math.log(b) - math.log(b0)) / (math.log(b1) - math.log(b0))
                return math.exp(math.log(t0) + w * (math.log(t1) - math.log(t0)))
        return pts[-1][1] * b / pts[-1][0]
    return f


ar, p2p = lat_fn("all_reduce"), lat_fn("send/recv")
runs = {f.stem: json.loads(f.read_text()) for f in sorted(RAW.glob("*.json"))}
rows = []
for label, d in runs.items():
    m, par = label.split("-", 1)
    for r in d["rounds"]:
        rows.append({"model": SHAPE[m]["name"], "GPUs": "1 Spark" if par == "tp1" else f"2 Sparks, {par.upper()}",
                     "users": r["users"], "TTFT ms": r["TTFT ms (median)"], "ITL ms": r["ITL ms (median)"],
                     "per-user tok/s": r["per-user tok/s"], "total tok/s": r["total tok/s"],
                     "_m": m, "_par": par})

pred = []
for m, sh in SHAPE.items():
    base = {r["users"]: r for r in rows if r["_m"] == m and r["_par"] == "tp1"}
    for u, b in base.items():
        step1 = b["ITL ms"]
        msg = sh["hidden"] * u * 2
        comm_tp = 2 * sh["layers"] * ar(msg) / 1e3
        step_tp2 = step1 / 2 + comm_tp
        step_pp2 = step1 + p2p(msg) / 1e3
        meas = {r["_par"]: r for r in rows if r["_m"] == m and r["users"] == u}
        pred.append({"model": sh["name"], "users": u, "1 Spark ITL ms (measured)": step1,
                     "TP=2 all-reduce time per step ms (napkin)": comm_tp,
                     "TP=2 ITL ms napkin": step_tp2,
                     "TP=2 ITL ms measured": meas.get("tp2", {}).get("ITL ms"),
                     "PP=2 ITL ms napkin (per token)": step_pp2,
                     "PP=2 ITL ms measured": meas.get("pp2", {}).get("ITL ms")})

save_table([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows], RES / "serving",
           "One Spark vs two (vLLM, lesson 25's client: ~589-token prompt, 256 new tokens)", floatfmt=".1f")
if pred:
    save_table(pred, RES / "napkin_vs_measured", "Decode step time: napkin (from lesson 35's NCCL) vs measured",
               floatfmt=".2f")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, m in zip(axes, SHAPE):
    for par, mk in (("tp1", "o-"), ("tp2", "s-"), ("pp2", "^-")):
        pts = sorted((r["users"], r["total tok/s"]) for r in rows if r["_m"] == m and r["_par"] == par)
        if pts:
            ax.plot(*zip(*pts), mk, label="1 Spark" if par == "tp1" else f"2 Sparks, {par.upper()}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("concurrent users")
    ax.set_ylabel("total tok/s")
    ax.set_title(SHAPE[m]["name"])
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(RES / "serving.png", dpi=120)
