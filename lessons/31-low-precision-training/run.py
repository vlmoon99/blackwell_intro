"""Lesson 31: run every variant on the same tokens, then the matmul benchmark, then tables and plots.

    uv run -q --with torchao lessons/31-low-precision-training/run.py            # full run (~50 min)
    uv run -q --with torchao lessons/31-low-precision-training/run.py --smoke    # tiny model, a few steps, saves nothing
    uv run -q --with torchao lessons/31-low-precision-training/run.py --report   # rebuild tables/plots only
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402
from train_lowp import VARIANTS, run  # noqa: E402

RES = HERE / "results"
RAW = RES / "raw"
ORDER = list(VARIANTS)


def report():
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(RAW.glob("*.json"))}
    runs = {v: runs[v] for v in ORDER if v in runs}
    if not runs:
        return
    base = runs.get("bf16")
    rows = [{"variant": v, "linears in low precision": r["linears converted"], "tokens M": r["tokens M"],
             "final val loss": r["final val loss"],
             "vs BF16": (r["final val loss"] - base["final val loss"]) if base else None,
             "tokens/s": r["tokens/s"], "speed vs BF16 eager": r["tokens/s"] / base["tokens/s"] if base else None,
             "model TFLOPS": r["model TFLOPS"], "peak memory GB": r["peak memory GB"]} for v, r in runs.items()]
    save_table(rows, RES / "training", "Same model, same tokens: block linears in BF16, FP8 or NVFP4", floatfmt=".3f")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for v, r in runs.items():
        h = r["history"]
        style = "-" if v.startswith(("bf16", "fp8")) else "--"
        for ax in axes:
            ax.plot([p["tokens M"] for p in h], [p["val loss"] for p in h], style, label=v)
    axes[0].set_title("validation loss")
    axes[1].set_title("last half, zoomed")
    lo = min(r["final val loss"] for r in runs.values())
    axes[1].set_ylim(lo - 0.02, lo + 0.25)
    axes[1].set_xlim(left=max(p["tokens M"] for r in runs.values() for p in r["history"]) / 2)
    for ax in axes:
        ax.set_xlabel("tokens (M)")
        ax.set_ylabel("loss (nats per byte)")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(RES / "training.png", dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.report:
        return report()
    RAW.mkdir(parents=True, exist_ok=True)
    for v in ORDER:
        if a.only and v not in a.only:
            continue
        f = RAW / f"{v}.json"
        if f.exists() and not a.smoke:
            print(f"== {v}: cached")
            continue
        r = run(v, "tiny" if a.smoke else "base", 12 if a.smoke else a.steps, batch=4 if a.smoke else 32,
                eval_every=4 if a.smoke else 100)
        print(f"== {v}: val {r['final val loss']:.3f}, {r['tokens/s']:.0f} tok/s", flush=True)
        if not a.smoke:
            f.write_text(json.dumps(r, indent=1))
    if not a.smoke:
        import bench_gemm
        bench_gemm.main()
        report()


if __name__ == "__main__":
    main()
