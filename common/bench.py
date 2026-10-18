"""Small helpers shared by all lessons: GPU timing, power sampling, result tables.

Usage from a lesson script:
    import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from common.bench import time_cuda, PowerSampler, save_table
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import threading
import time
from typing import Callable

import torch


def time_cuda(fn: Callable[[], object], warmup: int = 5, iters: int = 20) -> float:
    """Return average seconds per call of `fn`, measured with CUDA events.

    GPU work is asynchronous: Python returns before the GPU finishes.
    CUDA events are timestamps recorded *on the GPU*, so they measure real GPU time.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000.0 / iters


def time_for(fn: Callable[[], object], seconds: float = 3.0) -> tuple[float, int]:
    """Run `fn` repeatedly for about `seconds` (useful while sampling power).
    Returns (avg seconds per call, number of calls)."""
    per_call = time_cuda(fn, warmup=3, iters=5)
    iters = max(5, int(seconds / max(per_call, 1e-6)))
    return time_cuda(fn, warmup=0, iters=iters), iters


class PowerSampler:
    """Samples GPU power draw (watts) with nvidia-smi in a background thread.

        with PowerSampler() as p:
            run_benchmark()
        print(p.avg_watts)
    """

    def __init__(self, interval_ms: int = 100):
        self.interval = interval_ms / 1000
        self.samples: list[float] = []
        self._stop = threading.Event()

    def _read(self) -> float | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip()
            return float(out.splitlines()[0])
        except Exception:
            return None

    def _loop(self):
        while not self._stop.is_set():
            w = self._read()
            if w is not None:
                self.samples.append(w)
            time.sleep(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    @property
    def avg_watts(self) -> float:
        # skip the first samples: power ramps up when work starts
        s = self.samples[len(self.samples) // 4:] or self.samples
        return sum(s) / len(s) if s else float("nan")


def save_table(rows: list[dict], path: pathlib.Path, title: str = "", floatfmt: str = ".1f") -> str:
    """Print rows as a markdown table, and save them as .md and .json next to the script."""
    from tabulate import tabulate

    # Columns holding text (e.g. "1.2e-07") are printed as written, not re-parsed as numbers.
    keys = list(rows[0].keys()) if rows else []
    text_cols = [i for i, k in enumerate(keys) if any(isinstance(r.get(k), str) for r in rows)]
    md = tabulate(rows, headers="keys", tablefmt="github", floatfmt=floatfmt, disable_numparse=text_cols or False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".md").write_text((f"### {title}\n\n" if title else "") + md + "\n")
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    print(("\n" + title + "\n") if title else "")
    print(md)
    return md


def gpu_name() -> str:
    return torch.cuda.get_device_name(0)
