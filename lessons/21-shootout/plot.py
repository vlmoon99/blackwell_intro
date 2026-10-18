"""Lesson 21: the shootout in two pictures, from the harness output (results/eval/raw/*.json).

    uv run -q lessons/21-shootout/plot.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "results/eval/raw"
SKIP = {"own-imatrix-a16"}          # broken load in vLLM, see README section 4
FAMILY = {"fp8": ("FP8", "tab:blue"), "nvfp4": ("NVFP4", "tab:green"), "own": ("NVFP4, own recipe", "tab:olive"),
          "w4a16": ("INT4 W4A16", "tab:purple"), "exl3": ("EXL3", "tab:red"), "bf16": ("BF16", "black")}


def family(name):
    for key in ("exl3", "w4a16", "own", "fp8", "nvfp4", "bf16"):
        if key in name:
            return key
    return "bf16"


rows = [json.loads(f.read_text()) for f in sorted(RAW.glob("*.json"))]
rows = [r for r in rows if r["name"] not in SKIP and r["name"] != "bf16-repeat" and "speed" in r]
bf16 = next(r for r in rows if r["name"] == "bf16")

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
for r in rows:
    fam = family(r["name"])
    label, color = FAMILY[fam]
    kl = r.get("kl", {}).get("kl_mean", 1e-3) if r["name"] != "bf16" else 1e-3
    sp = r["speed"]
    for ax, x in zip(axes, (r["checkpoint_gb"], sp["decode_tok_s_single"], sp["throughput_tok_s_c32"])):
        ax.scatter(x, kl, color=color, s=50, label=label, marker="*" if fam == "exl3" else "o")
        ax.annotate(r["name"], (x, kl), textcoords="offset points", xytext=(4, 3), fontsize=7)
for ax, xl in zip(axes, ("checkpoint size (GB)", "decode tok/s, 1 user", "total tok/s, 32 users")):
    ax.set_yscale("log")
    ax.set_xlabel(xl)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("KL vs BF16 (nats, log; BF16 drawn at 0.001)")
h, l = axes[0].get_legend_handles_labels()
uniq = dict(zip(l, h))
axes[0].legend(uniq.values(), uniq.keys(), fontsize=8, loc="center right")
fig.suptitle("Qwen3-8B on one DGX Spark: quality vs size, single-user speed and many-user throughput "
             "(lower is better on the y axis)")
plt.tight_layout()
plt.savefig(HERE / "results/shootout.png", dpi=120)
print("wrote", HERE / "results/shootout.png")
