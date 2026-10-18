"""Lesson 14: why NVIDIA is so expensive. Turns the numbers we measured on GB10 plus public
prices (market.json, with sources) into $ per TFLOPS, $ per GB/s, tokens per dollar and per kWh."""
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
RES = HERE / "results"
M = json.loads((HERE / "market.json").read_text())
A = M["assumptions"]
HOURS = A["amortization_years"] * 365 * 24

# Qwen3-30B-A3B (the MoE from 06.10): 30.5 B params, 3.35 B active per token, KV cache 96 KiB per token
TOTAL, ACTIVE = 30.5e9, 3.35e9
KV_BYTES_PER_TOKEN = 48 * 4 * 128 * 2 * 2      # layers * kv_heads * head_dim * (K,V) * BF16 bytes
CTX = 4096


def best_format(c):
    """The smallest format the chip runs natively, and its bytes per weight."""
    if c.get("FP4"):
        return "NVFP4", c["FP4"], 4.5 / 8
    return "FP8", c["FP8"], 1.0


def main():
    fin = M["nvidia_financials"]
    rows = []
    for k in ("fy2025", "fy2026"):
        f = fin[k]
        rows.append({"year": f["period"], "revenue $B": f["revenue_B"], "data center $B": f["data_center_B"],
                     "data center share": f"{100 * f['data_center_B'] / f['revenue_B']:.0f}%",
                     "GAAP gross margin": f"{f['gaap_gross_margin_pct']:.1f}%"})
    save_table(rows, RES / "nvidia_financials", "1. NVIDIA's business (public results)")

    bom = M["bill_of_materials"]
    chips = {c["name"]: c for c in M["chips"]}
    rows = []
    for name in ("H100", "B200"):
        price = chips[f"{name} SXM" if name == "H100" else name]["price_usd"]
        cost = bom[name]["total_usd"]
        rows.append({"chip": name, "est. cost to make $": cost, "approx. price $": price,
                     "price / cost": f"{price / cost:.1f}x", "margin on the chip": f"{100 * (1 - cost / price):.0f}%"})
    save_table(rows, RES / "chip_margin", "2. Price vs estimated manufacturing cost (variable costs only, no R&D)")

    rows = []
    for c in M["chips"]:
        p = c["price_usd"]
        fmt, tf, _ = best_format(c)
        rows.append({"chip": c["name"], "numbers": c["perf"].split(":")[0], "price $": p,
                     "$ per BF16 TFLOPS": p / c["BF16"], f"$ per best-format TFLOPS": p / tf,
                     "best format": fmt, "$ per GB/s": p / c["bw_GBs"], "$ per GB of memory": p / c["mem_GB"]})
    save_table(rows, RES / "dollars_per_unit", "3. What a dollar buys (purchase price)")

    rows = []
    for c in M["chips"]:
        fmt, tf, bpw = best_format(c)
        kv_seq = KV_BYTES_PER_TOKEN * CTX                               # one user's KV cache, read every step
        # one user: read the active weights + its KV cache per token (memory-bound, 06.10)
        tok_s_1 = c["bw_GBs"] * 1e9 / (ACTIVE * bpw + kv_seq)
        # many users: fill the memory with KV caches. Each step reads ALL experts once (a big batch
        # touches all of them) plus every user's KV cache; compute at 50% of peak is checked too.
        usable = c["mem_GB"] * (0.9 if c["perf"] == "spec" else 115 / 128) * 1e9
        users = int((usable - TOTAL * bpw) // kv_seq)
        t_mem = (TOTAL * bpw + users * kv_seq) / (c["bw_GBs"] * 1e9)
        t_math = users * 2 * ACTIVE / (0.5 * tf * 1e12)
        tok_s_max = users / max(t_mem, t_math)
        own_per_h = c["price_usd"] / HOURS + c["watts"] / 1000 * A["electricity_usd_per_kWh"]
        r = {"chip": c["name"], "format": fmt, "1 user tok/s": f"{tok_s_1:,.0f}",
             "users that fit": users, "limit": "memory" if t_mem > t_math else "compute",
             "all users tok/s": f"{tok_s_max:,.0f}", "own: $/h": f"{own_per_h:.2f}",
             "own: M tok per $": f"{tok_s_max * 3600 / own_per_h / 1e6:.1f}"}
        if c["cloud_usd_per_h"]:
            r["rent: $/h (median)"] = f"{c['cloud_usd_per_h']:.2f}"
            r["rent: M tok per $"] = f"{tok_s_max * 3600 / c['cloud_usd_per_h'] / 1e6:.1f}"
        else:
            r["rent: $/h (median)"] = "-"
            r["rent: M tok per $"] = "-"
        r["M tok per kWh (all users)"] = f"{tok_s_max * 3600 / (c['watts'] / 1000) / 1e6:.1f}"
        rows.append(r)
    save_table(rows, RES / "tokens_per_dollar",
               f"4. Qwen3-30B-A3B decode economics (ctx {CTX}, {A['amortization_years']}-year amortisation, "
               f"${A['electricity_usd_per_kWh']}/kWh, 100% utilisation)")

    # chart: what each chip's purchase price buys, normalised to GB10 = 1
    gb10 = chips["DGX Spark (GB10)"]
    keys = [("best-format TFLOPS per $", lambda c: best_format(c)[1] / c["price_usd"]),
            ("GB/s per $", lambda c: c["bw_GBs"] / c["price_usd"]),
            ("GB of memory per $", lambda c: c["mem_GB"] / c["price_usd"])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.25
    for i, c in enumerate(M["chips"]):
        vals = [f(c) / f(gb10) for _, f in keys]
        ax.bar([j + i * width for j in range(len(keys))], vals, width, label=c["name"])
    ax.set_xticks([j + width for j in range(len(keys))])
    ax.set_xticklabels([k for k, _ in keys])
    ax.axhline(1, color="gray", lw=0.8)
    ax.set_ylabel("relative to DGX Spark (= 1)")
    ax.set_title("What a dollar of purchase price buys")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RES / "per_dollar.png", dpi=120)


if __name__ == "__main__":
    main()
