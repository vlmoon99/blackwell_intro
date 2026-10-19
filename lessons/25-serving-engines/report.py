"""Lesson 25: turn results/raw/*.json (one file per engine x format) into tables and a chart.
    uv run -q lessons/25-serving-engines/report.py
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

RES = pathlib.Path(__file__).resolve().parent / "results"
from common.gb10 import READ_GBS  # noqa: E402
BW = READ_GBS   # GB/s measured read bandwidth (lesson 16)
# GB read per decoded token at batch 1 (weights without the embedding table, lessons 17 and 19)
BYTES = {"bf16": 15.14, "fp8": 8.3, "nvfp4": 5.2,
         "q8_0": None, "q4_k_m": None}   # GGUF: filled from the file sizes below
for fmt, name in (("q8_0", "Qwen3-8B-Q8_0.gguf"), ("q4_k_m", "Qwen3-8B-Q4_K_M.gguf")):
    f = next((pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B-GGUF/snapshots").glob(f"*/{name}"), None)
    # the embedding table is ~7.6% of Qwen3-8B's parameters and only one row of it is read per token
    size = f.stat().st_size if f else {"q8_0": 8_709_518_112, "q4_k_m": 5_027_783_488}[fmt]   # measured file sizes
    BYTES[fmt] = size / 1e9 * 0.924
ENGINES = ["vllm", "sglang", "trtllm", "llamacpp"]


def main():
    runs = [json.loads(f.read_text()) for f in sorted((RES / "raw").glob("*.json"))]
    runs.sort(key=lambda r: (ENGINES.index(r["engine"]), list(BYTES).index(r["format"])))
    rows = []
    for r in runs:
        by = {x["users"]: x for x in r["rounds"]}
        g = lambda u, k: by.get(u, {}).get(k)
        rows.append({"engine": r["engine"], "format": r["format"], "startup s": r.get("startup s"),
                     "TTFT ms (1 user)": g(1, "TTFT ms (median)"), "tok/s (1 user)": g(1, "per-user tok/s"),
                     "bound tok/s": BW / BYTES[r["format"]], "% of bound": 100 * (g(1, "per-user tok/s") or 0) * BYTES[r["format"]] / BW,
                     "total tok/s (8)": g(8, "total tok/s"), "total tok/s (32)": g(32, "total tok/s"),
                     "per-user tok/s (32)": g(32, "per-user tok/s"), "ITL p99 ms (32)": g(32, "ITL ms (p99)"),
                     "TTFT ms (32)": g(32, "TTFT ms (median)"),
                     "errors": sum(len(x["errors"]) for x in r["rounds"])})
    if not rows:
        print("no results yet")
        return
    save_table(rows, RES / "engines", "Qwen3-8B on one GB10: 512-token prompt, 256 tokens out, greedy")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = [f"{r['engine']}\n{r['format']}" for r in rows]
    for ax, key, title in ((axes[0], "tok/s (1 user)", "one user: decode tok/s"),
                           (axes[1], "total tok/s (32)", "32 users: total tok/s")):
        vals = [r[key] or 0 for r in rows]
        colors = [f"C{ENGINES.index(r['engine'])}" for r in rows]
        ax.bar(range(len(rows)), vals, color=colors)
        if key == "tok/s (1 user)":
            ax.plot(range(len(rows)), [r["bound tok/s"] for r in rows], "k_", ms=18, label="bandwidth bound")
            ax.legend(fontsize=8)
        ax.set_xticks(range(len(rows)), labels, fontsize=7)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(RES / "engines.png", dpi=120)


if __name__ == "__main__":
    main()
