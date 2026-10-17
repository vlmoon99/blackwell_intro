"""Lesson 05: put our measured GB10 numbers next to A100 / H100 / B200 spec sheets."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.bench import save_table

HERE = pathlib.Path(__file__).parent
L = ROOT / "lessons"
chips = json.loads((HERE / "specs.json").read_text())["chips"]

# fill GB10 from our own measurements (run lessons 02 and 04 first)
ladder = {r["format"]: r for r in json.loads((L / "04-precision-ladder/results/ladder.json").read_text())}
bw = json.loads((L / "02-roofline/results/bandwidth.json").read_text())
gb10 = chips[-1]
for fmt, key in [("FP32", "FP32"), ("TF32", "TF32"), ("BF16", "BF16"), ("FP8", "FP8 e4m3"), ("FP4", "NVFP4")]:
    gb10[fmt] = round(ladder[key]["TFLOPS"], 1)
gb10["watts"] = round(sum(r["watts"] for r in ladder.values()) / len(ladder))  # GPU power while busy
gb10["bw_GBs"] = round(max(r["GB/s"] for r in bw[:2]))

fmts = ["FP32", "TF32", "BF16", "FP8", "FP4"]
rows = []
for c in chips:
    best = max(c[f] for f in fmts if c[f])
    rows.append({"chip": c["name"], "year": c["year"], **{f: c[f] if c[f] else "-" for f in fmts},
                 "best TFLOPS/W": round(best / c["watts"], 2), "mem GB": c["mem_GB"], "GB/s": c["bw_GBs"],
                 # one user chatting with a 70B model in 4-bit (~35 GB of weights): every token reads all weights
                 "70B@4bit tok/s (upper bound)": round(c["bw_GBs"] / 35, 1) if c["mem_GB"] >= 40 else "doesn't fit"})
save_table(rows, HERE / "results" / "comparison", "Dense peak TFLOPS (GB10 measured, others from spec sheets)")

print("\nWhat each generation added:")
for c in chips:
    print(f"  {c['arch']:20s} {c['new_in_gen']}")

# chart 1: best available math per chip, log scale
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
colors = {"FP32": "#9aa5b1", "TF32": "#c4ccd4", "BF16": "#5b8fd6", "FP8": "#e0a030", "FP4": "#c0504d"}
w = 0.16
for i, f in enumerate(fmts):
    xs = [j + (i - 2) * w for j in range(len(chips))]
    axes[0].bar(xs, [c[f] or 0 for c in chips], w, label=f, color=colors[f])
axes[0].set_yscale("log")
axes[0].set_xticks(range(len(chips)), [c["name"].replace(" MEASURED", "\n(measured)") for c in chips], fontsize=8)
axes[0].set_title("Peak dense TFLOPS by format (log)")
axes[0].legend(fontsize=8)
axes[1].bar([c["name"].split(" ")[0] for c in chips], [r["best TFLOPS/W"] for r in rows], color="#4a9a6a")
axes[1].set_title("Best TFLOPS per watt")
axes[2].bar([c["name"].split(" ")[0] for c in chips], [c["bw_GBs"] for c in chips], color="#7a5ba8")
axes[2].set_title("Memory bandwidth GB/s (decides LLM chat speed)")
fig.tight_layout()
fig.savefig(HERE / "results" / "comparison.png", dpi=110)
print(f"\nsaved {HERE / 'results' / 'comparison.png'}")
