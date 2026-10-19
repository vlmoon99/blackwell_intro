"""Lesson 35: turn the perftest outputs of link_bench.sh into tables and a plot (standard library + matplotlib)."""
import json
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RAW, RES = HERE / "results/raw", HERE / "results"
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402


def rows(path, ncols):
    """Numeric data lines of a perftest report: '#bytes ...' header, then lines of numbers."""
    out = []
    for line in (RAW / path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= ncols and all(re.fullmatch(r"[\d.]+", p) for p in parts[:ncols]):
            out.append([float(p) for p in parts[:ncols]])
    return out


def size(b):
    b = int(b)
    return f"{b >> 20} MiB" if b >= 1 << 20 else f"{b >> 10} KiB" if b >= 1 << 10 else f"{b} B"


bw1 = {int(r[0]): r[3] for r in rows("bw_sizes_q1.txt", 4)}   # bytes -> average Gb/s
bw4 = {int(r[0]): r[3] for r in rows("bw_sizes_q4.txt", 4)}
latw = {int(r[0]): r for r in rows("lat_write.txt", 6)}       # t_min, t_max, t_typical, t_avg
latr = {int(r[0]): r for r in rows("lat_read.txt", 6)}

table = []
for b in sorted(bw1):
    table.append({"message": size(b), "bytes": b,
                  "write BW, 1 QP (Gb/s)": bw1[b], "write BW, 4 QP (Gb/s)": bw4.get(b),
                  "GB/s (4 QP)": (bw4.get(b) or 0) / 8,
                  "write latency typical (µs)": latw[b][4] if b in latw else None,
                  "read latency typical (µs)": latr[b][4] if b in latr else None})
save_table(table, RES / "link_sizes", "RDMA over one rail: bandwidth and latency vs message size", floatfmt=".2f")

both = [rows(f"bw_rail_{r}_both.txt", 4)[-1][3] for r in ("a", "b")]
ping = (RAW / "ping.txt").read_text().strip()
rtt = float(ping.split("=")[1].split("/")[1]) * 1000          # avg RTT in µs
tcp = float(re.search(r"([\d.]+) Gb/s", (RAW / "tcp.txt").read_text()).group(1))
summary = [{"path": "RDMA write, 1 rail, best size", "Gb/s": max(bw4.values()), "GB/s": max(bw4.values()) / 8,
            "small-message latency (µs)": latw[min(latw)][4]},
           {"path": "RDMA write, both rails at once (sum)", "Gb/s": sum(both), "GB/s": sum(both) / 8,
            "small-message latency (µs)": None},
           {"path": "TCP, one stream, python sockets", "Gb/s": tcp, "GB/s": tcp / 8, "small-message latency (µs)": None},
           {"path": "ping (kernel ICMP round trip ÷ 2)", "Gb/s": None, "GB/s": None,
            "small-message latency (µs)": rtt / 2}]
save_table(summary, RES / "link_summary", "The CX7 link between two Sparks, measured", floatfmt=".2f")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
xs = sorted(bw1)
ax[0].plot(xs, [bw1[x] for x in xs], "o-", label="1 queue pair")
ax[0].plot(xs, [bw4.get(x) for x in xs], "s-", label="4 queue pairs")
ax[0].axhline(100, ls="--", color="gray", label="one rail ≈ 100 Gb/s (PCIe x4 half)")
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("message size (bytes)"); ax[0].set_ylabel("Gb/s")
ax[0].set_title("RDMA write bandwidth, one rail"); ax[0].legend(fontsize=8)
lx = sorted(latw)
ax[1].plot(lx, [latw[x][4] for x in lx], "o-", label="RDMA write")
ax[1].plot(sorted(latr), [latr[x][4] for x in sorted(latr)], "s-", label="RDMA read (round trip)")
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("message size (bytes)")
ax[1].set_ylabel("typical latency (µs)"); ax[1].set_title("RDMA latency, one rail"); ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(RES / "link.png", dpi=120)
(RES / "link.json").write_text(json.dumps({"both_rails_gbps": both, "ping_rtt_us": rtt, "tcp_gbps": tcp}, indent=1))
