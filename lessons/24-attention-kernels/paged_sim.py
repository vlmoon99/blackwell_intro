"""Lesson 24 · why paging: simulate a server that keeps Qwen3-8B KV caches in a fixed memory budget.
CPU only, a few seconds:  uv run -q lessons/24-attention-kernels/paged_sim.py

Three ways to give each request its KV memory:
  reserve max     contiguous block for the longest allowed sequence (32k tokens), the simplest engine
  exact, first-fit contiguous block of exactly the final length (needs to know the future: an optimistic baseline)
  paged (16)      fixed 16-token pages from a pool; a request's pages can be anywhere (vLLM's PagedAttention)
Requests wait in a FIFO queue. Memory use is averaged only while someone is waiting (a saturated server).
"""
import heapq
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402

RES = HERE / "results"
KV_PER_TOKEN = 2 * 36 * 8 * 128 * 2          # K and V, 36 layers, 8 KV heads, head_dim 128, BF16 = 147,456 bytes
BUDGET_GB = 40                                 # what's left for KV after weights and activations (assumption)
BUDGET = int(BUDGET_GB * 1e9 // KV_PER_TOKEN)  # in tokens
MAX_LEN, PAGE, N_REQ = 32768, 16, 4000


def workload(seed=0):
    rng = np.random.default_rng(seed)
    prompt = rng.lognormal(np.log(600), 1.0, N_REQ)        # median 600-token prompt, long tail (documents, code)
    output = rng.lognormal(np.log(300), 0.8, N_REQ)        # median 300-token answer
    return np.clip(prompt + output, 16, MAX_LEN).astype(int)


class ContiguousFirstFit:
    """A linear address space of BUDGET token slots; each request needs one unbroken block."""

    def __init__(self):
        self.free = [(0, BUDGET)]                      # sorted (start, size)

    def alloc(self, n):
        for i, (s, z) in enumerate(self.free):
            if z >= n:
                self.free[i:i + 1] = [(s + n, z - n)] if z > n else []
                return (s, n)
        return None

    def release(self, blk):
        self.free.append(blk)
        self.free.sort()
        merged = [self.free[0]]
        for s, z in self.free[1:]:
            ps, pz = merged[-1]
            if ps + pz == s:
                merged[-1] = (ps, pz + z)
            else:
                merged.append((s, z))
        self.free = merged

    def free_total(self):
        return sum(z for _, z in self.free)


def simulate(lengths, policy):
    """Each request occupies memory for `length` time steps (decode one token per step). Returns time-averaged stats."""
    t, queue, active = 0.0, list(range(len(lengths))), []        # active: heap of (finish_time, req, block)
    alloc = ContiguousFirstFit() if policy != "paged (16)" else None
    free_pages = BUDGET // PAGE
    area_conc = area_used = area_reserved = 0.0
    blocked_with_room = 0
    t_busy = 0.0
    while queue or active:
        # admit in FIFO order while the head of the queue fits
        while queue:
            L = lengths[queue[0]]
            need = {"reserve max": MAX_LEN, "exact, first-fit": L}.get(policy, -(-L // PAGE))
            if policy == "paged (16)":
                if need > free_pages:
                    break
                free_pages -= need
                blk = need
            else:
                blk = alloc.alloc(need)
                if blk is None:
                    blocked_with_room += alloc.free_total() >= need     # enough memory in total, but in pieces
                    break
            r = queue.pop(0)
            heapq.heappush(active, (t + L, r, blk))
        finish, r, blk = heapq.heappop(active)
        dt = finish - t
        conc = len(active) + 1
        used = sum(lengths[x] for _, x, _ in active) + lengths[r]
        reserved = (sum((b * PAGE if policy == "paged (16)" else b[1]) for _, _, b in active)
                    + (blk * PAGE if policy == "paged (16)" else blk[1]))
        if queue:                        # measure only while someone is waiting (not the final drain)
            area_conc += conc * dt
            area_used += used * dt
            area_reserved += reserved * dt
            t_busy += dt
        t = finish
        if policy == "paged (16)":
            free_pages += blk
        else:
            alloc.release(blk)
    T = t_busy
    return {"policy": policy, "avg concurrent requests": float(area_conc / T),
            "memory holding real tokens": f"{100 * area_used / (BUDGET * T):.1f}%",
            "memory reserved but empty": f"{100 * (area_reserved - area_used) / (BUDGET * T):.1f}%",
            "memory free (fragments, or too small for the next request)": f"{100 * (1 - area_reserved / (BUDGET * T)):.1f}%",
            "admissions blocked by fragmentation": int(blocked_with_room),
            "time to serve all (steps)": int(round(t))}


def main():
    lengths = [int(x) for x in workload()]
    print(f"budget {BUDGET_GB} GB = {BUDGET:,} tokens of Qwen3-8B KV ({KV_PER_TOKEN:,} bytes/token); "
          f"request length median {int(np.median(lengths))}, mean {int(np.mean(lengths))}, p99 {int(np.percentile(lengths, 99))}")
    rows = [simulate(lengths, p) for p in ("reserve max", "exact, first-fit", "paged (16)")]
    base = rows[0]["time to serve all (steps)"]
    for r in rows:
        r["throughput vs reserve max"] = f"{base / r['time to serve all (steps)']:.1f}×"
    save_table(rows, RES / "paged_sim",
               f"{N_REQ:,} requests, {BUDGET_GB} GB of KV memory ({BUDGET:,} tokens), median length "
               f"{int(np.median(lengths))}, max {MAX_LEN:,}")


if __name__ == "__main__":
    main()
