"""Lesson 32: tables and plot from the training logs and the lesson 19 harness results (CPU only).

    uv run -q lessons/32-qat-distillation/report.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402

RES = HERE / "results"
KEY = "KL vs BF16 (wikitext, W4A4 fake)"


def main():
    runs = {p.stem.replace("train_", ""): json.loads(p.read_text()) for p in sorted(RES.glob("train_*.json"))}
    if runs:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for tag, r in runs.items():
            h = r["history"]
            ax[0].plot([p["tokens M"] for p in h], [p[KEY] for p in h], "o-", label=tag)
            ax[1].plot([p["tokens M"] for p in h], [p["C4 loss W4A4 fake"] - p["C4 loss BF16"] for p in h], "o-", label=tag)
        ax[0].set_title("KL to BF16 on held-out wikitext (W4A4, fake quant)")
        ax[1].set_title("C4 loss gap to BF16 (held-out)")
        for a in ax:
            a.set_xlabel("training tokens (M)")
            a.set_ylim(bottom=0)
            a.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(RES / "training.png", dpi=120)
        save_table([{"run": t, "tokens M": r["tokens M"], "train min": r["train s"] / 60, "tokens/s": r["tokens/s"],
                     "peak memory GB": r["peak memory GB"], "KL before": r["history"][0][KEY],
                     "KL after": r["history"][-1][KEY],
                     "KL change": r["history"][-1][KEY] / r["history"][0][KEY] - 1,
                     "C4 gap before": r["history"][0]["C4 loss W4A4 fake"] - r["history"][0]["C4 loss BF16"],
                     "C4 gap after": r["history"][-1]["C4 loss W4A4 fake"] - r["history"][-1]["C4 loss BF16"]}
                    for t, r in runs.items()], RES / "training", "Training through fake NVFP4 (LoRA, W4A4)", floatfmt=".4f")

    raw = RES / "eval" / "raw"
    if raw.exists():
        rows = []
        for name in ("llmc-nvfp4", "l32-qat-nvfp4", "l32-distill-nvfp4", "l32-qat-merged-bf16", "l32-distill-merged-bf16"):
            f = raw / f"{name}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            pm = lambda t: (f"{100 * r[t + '_paired']['diff']:+.1f} ± {100 * r[t + '_paired']['ci95']:.1f}"
                            if t + "_paired" in r else "-")
            rows.append({"model": name, "KL vs BF16": r.get("kl", {}).get("kl_mean"), "top-1 agree": r.get("kl", {}).get("top1_agree"),
                         "perplexity": r.get("perplexity"),
                         "GSM8K": r["gsm8k"]["accuracy"] * 100 if "gsm8k" in r else None, "GSM8K vs BF16": pm("gsm8k"),
                         "MMLU": r["mmlu"]["accuracy"] * 100 if "mmlu" in r else None, "MMLU vs BF16": pm("mmlu")})
        if rows:
            save_table(rows, RES / "summary", "Real NVFP4 checkpoints after training vs the plain baseline (lesson 19 harness)",
                       floatfmt=".4f")


if __name__ == "__main__":
    main()
