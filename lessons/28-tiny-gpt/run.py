"""Lesson 28: every experiment of the lesson, one after the other (~30 min on an idle GB10).

    uv run -q lessons/28-tiny-gpt/run.py            # MFU ladder, memory, main training run, scaling peek
    uv run -q lessons/28-tiny-gpt/run.py --smoke    # 2-minute check of the whole pipeline, saves nothing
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
sys.path.insert(0, str(HERE))
from common.bench import save_table  # noqa: E402
from model import GPT, SIZES, n_params  # noqa: E402
from train import RES, peak_bf16_tflops, train  # noqa: E402

SMOKE = "--smoke" in sys.argv


def mfu_ladder():
    """Same model, same data: how far each change moves the achieved TFLOPS."""
    s = 30 if SMOKE else 200
    size = "small" if SMOKE else "base"
    runs = [("FP32, eager", dict(amp=False, compile_=False, batch=16)),
            ("BF16 autocast, eager", dict(amp=True, compile_=False, batch=16)),
            ("BF16, torch.compile", dict(amp=True, compile_=True, batch=16)),
            ("BF16, compile, batch 64", dict(amp=True, compile_=True, batch=64))]
    rows = []
    for label, kw in runs:
        r = train(size, steps=s, eval_every=10_000, sample_every=0, save=False, measure_from=s // 3, log=False, **kw)
        rows.append({"setup": label, "model": f"{size} ({r['params M (non-embedding)']:.0f} M)",
                     "tokens per step": r["tokens per step"], "tokens/s": r["tokens/s"], "TFLOPS": r["TFLOPS"],
                     "MFU %": r["MFU %"], "peak memory GB": r["peak memory GB"]})
        print(rows[-1], flush=True)
    if not SMOKE:   # a bigger model keeps the tensor cores busier
        r = train("large", steps=s, batch=32, eval_every=10_000, sample_every=0, save=False, measure_from=s // 3, log=False)
        rows.append({"setup": "BF16, compile, batch 32", "model": f"large ({r['params M (non-embedding)']:.0f} M)",
                     "tokens per step": r["tokens per step"], "tokens/s": r["tokens/s"], "TFLOPS": r["TFLOPS"],
                     "MFU %": r["MFU %"], "peak memory GB": r["peak memory GB"]})
    return rows


def memory_rows(ladder):
    """Measured peak memory vs the textbook budget: FP32 weights + grads + AdamW's two moments = 16 bytes per
    parameter, plus activations (≈ 34·s·b·d·L bytes for BF16 training without recomputation, Korthikanti et al.
    2022; the 5·a·s²·b attention-score term is gone because SDPA never stores the T x T matrix)."""
    rows = []
    for r in ladder:
        size = r["model"].split()[0]
        c = SIZES[size]
        n_all = sum(p.numel() for p in GPT(c).parameters())
        b = r["tokens per step"] // c.seq
        state = 16 * n_all / 1e9
        act = 34 * c.seq * b * c.d * c.layers / 1e9 if "BF16" in r["setup"] else None
        rows.append({"setup": f"{r['setup']} · {size}", "params M": n_all / 1e6, "weights+grads+Adam GB (16 B/param)": state,
                     "activations GB (34·s·b·d·L)": act if act is not None else "-",
                     "formula total GB": state + act if act is not None else "-", "measured peak GB": r["peak memory GB"]})
    return rows


def main_run():
    steps = 60 if SMOKE else 4000
    r = train("small" if SMOKE else "base", steps=steps, batch=32, lr=1e-3, warmup=200 if not SMOKE else 10,
              eval_every=max(10, steps // 40), sample_every=max(20, steps // 4), save=not SMOKE, tag="main")
    return r


def scaling(main):
    """Same token budget for three sizes: does a bigger model learn more from the same data?"""
    steps = 30 if SMOKE else 1500
    out = []
    for size in (["tiny"] if SMOKE else ["tiny", "small", "base"]):
        r = train(size, steps=steps, batch=32, lr=1e-3 if size != "tiny" else 2e-3, warmup=min(150, steps // 10),
                  eval_every=steps // 3, sample_every=0, save=False, tag=f"scale-{size}", log=False)
        out.append({"model": size, "params M (non-embedding)": r["params M (non-embedding)"],
                    "tokens seen M": steps * r["tokens per step"] / 1e6, "final val loss": r["final val loss"],
                    "bits per byte": r["final val loss"] / 0.6931, "train minutes": r["wall s"] / 60})
        print(out[-1], flush=True)
    out.append({"model": "base, main run", "params M (non-embedding)": main["params M (non-embedding)"],
                "tokens seen M": main["steps"] * main["tokens per step"] / 1e6, "final val loss": main["final val loss"],
                "bits per byte": main["final val loss"] / 0.6931, "train minutes": main["wall s"] / 60})
    return out


def plots(main, scale):
    h = main["history"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot([x["tokens M"] for x in h], [x["train loss"] for x in h], label="train (one batch)")
    ax[0].plot([x["tokens M"] for x in h], [x["val loss"] for x in h], label="validation")
    ax[0].axhline(5.545, ls=":", c="gray")
    ax[0].text(0, 5.4, "ln 256: uniform guess", fontsize=8, color="gray")
    ax[0].set_xlabel("tokens (bytes) seen, millions")
    ax[0].set_ylabel("cross-entropy (nats per byte)")
    ax[0].set_title(f"Training the {main['params M (non-embedding)']:.0f} M model")
    ax[0].legend()
    ax[1].plot([s["params M (non-embedding)"] for s in scale[:-1]], [s["final val loss"] for s in scale[:-1]], "o-")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("non-embedding parameters, millions (log)")
    ax[1].set_ylabel("validation loss after the same tokens")
    ax[1].set_title("Bigger model, same data: lower loss")
    plt.tight_layout()
    plt.savefig(RES / "training.png", dpi=120)


def main():
    RES.mkdir(exist_ok=True)
    peak = peak_bf16_tflops()
    print(f"BF16 peak from lesson 02: {peak:.1f} TFLOPS", flush=True)
    ladder = mfu_ladder()
    mem = memory_rows(ladder)
    main_r = main_run()
    scale = scaling(main_r)
    if SMOKE:
        print("smoke OK:", {"ladder": len(ladder), "main val loss": main_r["final val loss"], "scaling": len(scale)})
        return
    save_table(ladder, RES / "mfu", f"Throughput and MFU (peak = {peak:.1f} BF16 TFLOPS measured in lesson 02)")
    save_table(mem, RES / "memory", "Training memory: textbook budget vs measured peak", floatfmt=".2f")
    save_table(scale, RES / "scaling", "Same tokens, different sizes", floatfmt=".3f")
    (RES / "samples.md").write_text("### Samples from the main run (prompt: \"Once upon a time\", T = 0.8, top-k 40)\n\n" +
                                    "\n".join(f"**step {s['step']} (val loss {s['val loss']:.2f})**\n\n```\n{s['text']}\n```\n"
                                              for s in main_r["samples"]))
    plots(main_r, scale)


if __name__ == "__main__":
    main()
