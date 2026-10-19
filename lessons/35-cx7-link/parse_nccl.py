"""Lesson 35: tables and plot from nccl_bench.py outputs (results/raw/<transport>.json)."""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RAW, RES = HERE / "results/raw", HERE / "results"
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402

NAMES = {"ib2": "NCCL RDMA, both rails", "ib1": "NCCL RDMA, one rail", "socket": "NCCL TCP sockets"}
data = {k: json.loads((RAW / f"{k}.json").read_text()) for k in NAMES if (RAW / f"{k}.json").exists()}


def size(b):
    return f"{b >> 30} GiB" if b >= 1 << 30 else f"{b >> 20} MiB" if b >= 1 << 20 else f"{b >> 10} KiB" if b >= 1 << 10 else f"{b} B"


rows = []
for k, d in data.items():
    for op in ("all_reduce", "all_gather", "send/recv"):
        pts = [r for r in d if r["op"] == op]
        small, big = pts[0], max(pts, key=lambda r: r["busbw GB/s"])
        mid = next(r for r in pts if r["bytes"] == 8 << 20)
        rows.append({"transport": NAMES[k], "op": op, "8 B latency (µs)": small["us"],
                     "8 MiB busbw (GB/s)": mid["busbw GB/s"], "peak busbw (GB/s)": big["busbw GB/s"],
                     "peak at": size(big["bytes"]), "peak (Gb/s)": big["busbw GB/s"] * 8})
save_table(rows, RES / "nccl_summary", "NCCL between the two Sparks' GPUs: latency and bus bandwidth", floatfmt=".2f")

detail = [{"transport": NAMES[k], "op": r["op"], "message": size(r["bytes"]), "time (µs)": r["us"],
           "busbw (GB/s)": r["busbw GB/s"]} for k, d in data.items() for r in d if r["op"] == "all_reduce"]
save_table(detail, RES / "nccl_allreduce", "all_reduce time vs message size", floatfmt=".2f")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, op in zip(axes, ("all_reduce", "all_gather", "send/recv")):
    for k, d in data.items():
        pts = [r for r in d if r["op"] == op]
        ax.plot([r["bytes"] for r in pts], [r["busbw GB/s"] for r in pts], "o-", label=NAMES[k])
    ax.axhline(24.2, ls="--", color="gray", label="RDMA both rails, raw (24.2 GB/s)")
    ax.axhline(13.4, ls=":", color="gray", label="RDMA one rail, raw (13.4 GB/s)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("message size (bytes)")
    ax.set_title(op)
axes[0].set_ylabel("bus bandwidth (GB/s)")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(RES / "nccl.png", dpi=120)
