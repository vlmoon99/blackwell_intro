"""Lesson 37: tables from results/raw (dist_gpt.py and dist_lora.py outputs)."""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RAW, RES = HERE / "results/raw", HERE / "results"
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402

LINK_GBS = 24.2   # both rails, raw RDMA (lesson 35)
rows = []
for size in ("base", "large"):
    one = RAW / f"gpt-{size}-single-1.json"
    if not one.exists():
        continue
    one = json.loads(one.read_text())
    rows.append({"model": f"tiny GPT {size} ({one['params M']:.0f} M)", "setup": "1 Spark", "tokens/s": one["tokens/s (all GPUs)"],
                 "step ms": one["step ms"], "scaling vs 1 Spark": 1.0, "efficiency": 1.0,
                 "grad sync adds (ms)": None, "napkin: grads ÷ link (ms)": None,
                 "peak GB": one["peak GPU memory GB"]})
    for mode in ("ddp", "fsdp"):
        f = RAW / f"gpt-{size}-{mode}-2.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        s = r["tokens/s (all GPUs)"] / one["tokens/s (all GPUs)"]
        sync = r["step ms"] - r["step ms without grad sync"] if r.get("step ms without grad sync") else None
        rows.append({"model": f"tiny GPT {size} ({r['params M']:.0f} M)", "setup": f"2 Sparks, {mode.upper()}",
                     "tokens/s": r["tokens/s (all GPUs)"], "step ms": r["step ms"], "scaling vs 1 Spark": s,
                     "efficiency": s / 2, "grad sync adds (ms)": sync,
                     # all-reduce of FP32 grads between 2 GPUs: each byte crosses the link once each way
                     "napkin: grads ÷ link (ms)": r["grad bytes per step (fp32)"] / (LINK_GBS * 1e9) * 1e3,
                     "peak GB": r["peak GPU memory GB"]})
one = RAW / "lora-8b-1.json"
two = RAW / "lora-8b-2.json"
if one.exists():
    o = json.loads(one.read_text())
    rows.append({"model": "Qwen3-8B LoRA r16 (lesson 30)", "setup": "1 Spark", "tokens/s": o["tokens/s (all GPUs)"],
                 "step ms": o["step s"] * 1e3, "scaling vs 1 Spark": 1.0, "efficiency": 1.0,
                 "grad sync adds (ms)": None, "napkin: grads ÷ link (ms)": None, "peak GB": o["peak GPU memory GB"]})
    if two.exists():
        t = json.loads(two.read_text())
        s = t["tokens/s (all GPUs)"] / o["tokens/s (all GPUs)"]
        rows.append({"model": "Qwen3-8B LoRA r16 (lesson 30)", "setup": "2 Sparks, DDP", "tokens/s": t["tokens/s (all GPUs)"],
                     "step ms": t["step s"] * 1e3, "scaling vs 1 Spark": s, "efficiency": s / 2,
                     "grad sync adds (ms)": None,
                     "napkin: grads ÷ link (ms)": t["trainable M"] * 1e6 * 4 / (LINK_GBS * 1e9) * 1e3,
                     "peak GB": t["peak GPU memory GB"]})
save_table(rows, RES / "scaling", "Training on one Spark vs two (weak scaling: same batch per GPU)", floatfmt=".2f")
