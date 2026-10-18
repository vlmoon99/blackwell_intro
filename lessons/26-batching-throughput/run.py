"""Lesson 26 · Step 2+3: run every measurement in its own vLLM container, then build the tables and plots.

    uv run -q lessons/26-batching-throughput/run.py               # everything (~30 min), skips what's done
    uv run -q lessons/26-batching-throughput/run.py --report      # rebuild tables/plots from results/raw/
    uv run -q lessons/26-batching-throughput/run.py --smoke       # Qwen3-0.6B, 2 sizes, checks the plumbing

Needs the vLLM image for GB10 (VLLM_IMAGE, default vllm-node:latest) and the models in the HF cache:
    hf download Qwen/Qwen3-8B && hf download Qwen/Qwen3-8B-FP8 && hf download nvidia/Qwen3-8B-NVFP4
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from common.bench import save_table  # noqa: E402
import napkin  # noqa: E402

RES, RAW, BUILD = HERE / "results", HERE / "results" / "raw", HERE / "build"
IMAGE = os.environ.get("VLLM_IMAGE", "vllm-node:latest")
HF = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface"))
MODELS = {"BF16": "Qwen/Qwen3-8B", "FP8": "Qwen/Qwen3-8B-FP8", "NVFP4": "nvidia/Qwen3-8B-NVFP4"}
CHUNKS = [8192, 2048, 512]       # max_num_batched_tokens for the interference test (8192 = whole prompt at once)


def snapshot(repo: str) -> str | None:
    d = HF / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots"
    s = sorted(d.glob("*")) if d.exists() else []
    return "/hf/" + str(s[-1].relative_to(HF)) if s else None


def run(name: str, repo: str, extra: list[str]) -> bool:
    if (RAW / f"{name}.json").exists():
        print(f"== {name}: done already")
        return True
    model = snapshot(repo)
    if model is None:
        print(f"== {name}: SKIPPED, {repo} is not downloaded")
        return False
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = ["docker", "run", "--rm", "--name", f"bi-l26-{name.lower()}", "--gpus", "all", "--ipc=host",
           "--memory", os.environ.get("BI_MEM", "70g"), "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", "HOME=/tmp", "-e", "HF_HOME=/hf", "-e", "HF_HUB_OFFLINE=1",
           "-v", f"{HF}:/hf", "-v", f"{ROOT}:/work", "-w", "/work", IMAGE,
           "python3", "lessons/26-batching-throughput/worker.py", "--name", name, "--model", model,
           "--out", str(RAW.relative_to(ROOT)), *extra]
    log = BUILD / f"{name}.log"
    print(f"== {name}: running (log {log.relative_to(ROOT)})", flush=True)
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"   exit {rc} after {time.time() - t0:.0f}s", flush=True)
    if rc != 0 or not (RAW / f"{name}.json").exists():
        print("   " + "\n   ".join(log.read_text().splitlines()[-12:]))
        return False
    # vLLM logs how many tokens of KV cache it could allocate: that is the capacity limit (section 4)
    txt = log.read_text()
    kv = re.findall(r"GPU KV cache size: ([\d,]+) tokens", txt)
    conc = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", txt)
    wg = re.findall(r"Model loading took ([\d.]+) GiB", txt)
    kvd = re.findall(r"kv_cache_dtype=([a-z0-9_]+)", txt)
    d = json.loads((RAW / f"{name}.json").read_text())
    d["kv_cache_tokens"] = int(kv[-1].replace(",", "")) if kv else None
    d["max_concurrency"] = {"tokens per request": int(conc[-1][0].replace(",", "")), "x": float(conc[-1][1])} if conc else None
    d["weights_gib"] = float(wg[-1]) if wg else None
    d["kv_cache_dtype"] = kvd[-1] if kvd else None
    (RAW / f"{name}.json").write_text(json.dumps(d, indent=1))
    return True


def report():
    RES.mkdir(exist_ok=True)
    curves = {f: json.loads((RAW / f"curve-{f}.json").read_text()) for f in MODELS if (RAW / f"curve-{f}.json").exists()}
    for f, d in curves.items():   # older raw files: read the KV cache dtype from the saved log
        if "kv_cache_dtype" not in d and (BUILD / f"curve-{f}.log").exists():
            m = re.findall(r"kv_cache_dtype=([a-z0-9_]+)", (BUILD / f"curve-{f}.log").read_text())
            d["kv_cache_dtype"] = m[-1] if m else None

    def kv_bytes(d):   # NVIDIA's NVFP4 checkpoint ships an FP8 KV cache ("kv_cache_quant_algo": "FP8")
        return napkin.KV_BYTES // 2 if str(d.get("kv_cache_dtype", "")).startswith("fp8") else napkin.KV_BYTES

    if curves:
        rows = [{"format": f, **r} for f, d in curves.items() for r in d["rows"]]
        save_table(rows, RES / "curve", "vLLM, Qwen3-8B: N users at once, 512-token prompts, 256 new tokens", floatfmt=".1f")
        # napkin at the average context during decode (512 prompt + 128 generated on average)
        ctx = 512 + 128
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for f, d in curves.items():
            us = [r["users"] for r in d["rows"]]
            l, = axes[0].plot(us, [r["decode tok/s all users"] for r in d["rows"]], "o-", label=f"{f} measured")
            axes[0].plot(us, [napkin.step(f, u, ctx, kv_bytes(d))["tok/s all users"] for u in us], "--",
                         color=l.get_color(), alpha=0.6, label=f"{f} napkin")
            axes[1].plot(us, [r["decode tok/s per user"] for r in d["rows"]], "o-", color=l.get_color(), label=f)
        for ax, t in zip(axes, ["decode tokens/s, all users", "decode tokens/s, per user"]):
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("concurrent users")
            ax.set_title(t)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(RES / "curve.png", dpi=120)
        plt.close(fig)
        cmp = []
        for f, d in curves.items():
            for r in d["rows"]:
                n = napkin.step(f, r["users"], ctx, kv_bytes(d))
                cmp.append({"format": f, "KV cache": d.get("kv_cache_dtype"), "users": r["users"],
                            "step ms measured": r["decode step ms"], "step ms napkin": n["step ms"],
                            "tok/s measured": r["decode tok/s all users"], "tok/s napkin": n["tok/s all users"],
                            "measured / napkin": n["step ms"] / r["decode step ms"]})
        save_table(cmp, RES / "vs_napkin", f"Decode: measured vs napkin (context {ctx} = 512 prompt + 128 generated on average)",
                   floatfmt=".2f")
        cap = [{"format": f, "KV cache": d.get("kv_cache_dtype"), "weights GiB (vLLM)": d.get("weights_gib"), "KV cache tokens (vLLM)": d.get("kv_cache_tokens"),
                "users at 4096 tokens": (d["kv_cache_tokens"] // 4096) if d.get("kv_cache_tokens") else None,
                "napkin users at 4096 (BF16 KV)": napkin.capacity(f)["users at 4096 tokens"],
                "napkin users at 4096 (this KV)": int(napkin.capacity(f)["KV tokens"] * napkin.KV_BYTES / kv_bytes(d) // 4096)}
               for f, d in curves.items()]
        save_table(cap, RES / "capacity", "KV cache capacity at gpu_memory_utilization 0.45 (from vLLM's log)", floatfmt=".1f")

    inter = {c: json.loads((RAW / f"interference-{c}.json").read_text()) for c in CHUNKS
             if (RAW / f"interference-{c}.json").exists()}
    if inter:
        rows = [{"max tokens per step": c, **{k: v for k, v in d["result"].items() if not isinstance(v, list)}}
                for c, d in inter.items()]
        save_table(rows, RES / "interference", "16 users decoding, a 4,096-token prompt arrives (BF16)", floatfmt=".1f")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for c, d in inter.items():
            r = d["result"]
            s0 = r["inject at step"] - 20
            ax.plot(range(-20, len(r["step ms"]) - s0 - 20), r["step ms"][s0:], label=f"max {c} tokens per step")
        ax.axvline(0, color="gray", ls=":")
        ax.set_xlabel("step (0 = long prompt arrives)")
        ax.set_ylabel("step time, ms (every decoding user waits this long)")
        ax.set_title("Prefill vs decode: one long prompt stalls everyone")
        ax.legend()
        plt.tight_layout()
        plt.savefig(RES / "interference.png", dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        global RAW, RES, BUILD
        RES = BUILD = HERE / "build" / "smoke"
        RAW = RES / "raw"
        os.environ.setdefault("BI_MEM", "20g")
        ok = run("smoke-curve", "Qwen/Qwen3-0.6B", ["--mode", "curve", "--users", "1,8", "--gen", "32", "--gpu-mem", "0.10"])
        ok &= run("smoke-interference", "Qwen/Qwen3-0.6B", ["--mode", "interference", "--gpu-mem", "0.10",
                                                             "--max-batched-tokens", "512", "--long-len", "1024"])
        print("smoke", "OK" if ok else "FAILED")
        return
    if not args.report:
        for f, repo in MODELS.items():
            run(f"curve-{f}", repo, ["--mode", "curve"])
        for c in CHUNKS:
            run(f"interference-{c}", MODELS["BF16"], ["--mode", "interference", "--max-batched-tokens", str(c)])
    report()


if __name__ == "__main__":
    main()
