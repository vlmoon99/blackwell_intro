"""Lesson 19 · Step 3: the evaluation harness. Runs every model in a config, then compares them to the reference.

    uv run -q lessons/19-eval-harness/eval.py                          # all models in models.json
    uv run -q lessons/19-eval-harness/eval.py --only nvfp4-nvidia      # one model
    uv run -q lessons/19-eval-harness/eval.py --compare-only           # just rebuild the tables

Each model runs in its own vLLM container (worker.py). Results are cached per model, so the harness
is resumable: models that are already measured are skipped. Delete models/eval_cache/<name>/worker.json
(or one metric inside it) to re-measure.

Outputs (in this lesson's results/):
  raw/<name>.json       every number for one model (per-question correctness included)
  comparison.md/.json   the one table: size, KL vs reference, perplexity, GSM8K, MMLU, speed
  paired.md/.json       task accuracy differences vs the reference on the same questions, with 95% CIs
  cost.md/.json         how long each metric took per model
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

CACHE = ROOT / "models" / "eval_cache"
RES = HERE / "results"
RAW = RES / "raw"
IMAGE = os.environ.get("VLLM_IMAGE", "vllm-node:latest")
HF_HOME = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache" / "huggingface"))
from common.gb10 import READ_GBS as BW_GBS  # noqa: E402  measured read bandwidth, lesson 16
EMBED_GB = 151936 * 4096 * 2 / 1e9  # embed_tokens (BF16): loaded, but only one row is read per token
ALL_METRICS = ["logprobs", "gsm8k", "mmlu", "speed"]
# engine -> (image, command). Lesson 21 adds exllamav3 for EXL3 checkpoints, with a worker that writes the same files.
ENGINES = {"vllm": [IMAGE, "python3", "lessons/19-eval-harness/worker.py"],
           "exl3": [os.environ.get("EXL3_IMAGE", "bi-exl3:local"), "python3", "lessons/21-shootout/worker_exl3.py"]}


# ---------------------------------------------------------------- running models
def snapshot_dir(path: str) -> pathlib.Path | None:
    p = ROOT / path
    if p.exists():
        return p
    d = HF_HOME / "hub" / ("models--" + path.replace("/", "--")) / "snapshots"
    snaps = sorted(d.glob("*")) if d.exists() else []
    return snaps[-1] if snaps else None


def checkpoint_gb(path: str) -> float | None:
    d = snapshot_dir(path)
    if d is None:
        return None
    return sum(f.resolve().stat().st_size for f in d.glob("*.safetensors")) / 1e9


def run_model(m: dict, settings: dict):
    name = m["name"]
    wj = CACHE / name / "worker.json"
    have = json.loads(wj.read_text()) if wj.exists() else {}
    want = m.get("metrics", ",".join(ALL_METRICS)).split(",")
    todo = [x for x in want if x not in have]
    if not todo:
        print(f"== {name}: cached")
        return
    d = snapshot_dir(m["path"])
    if d is None:
        print(f"== {name}: SKIPPED, {m['path']} is not downloaded")
        return
    model_arg = str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else "/hf/" + str(d.relative_to(HF_HOME))
    (CACHE / name).mkdir(parents=True, exist_ok=True)
    (CACHE / "home").mkdir(parents=True, exist_ok=True)
    cmd = ["docker", "run", "--rm", "--name", f"bi-eval-{name}", "--gpus", "all", "--ipc=host",
           "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", "HOME=/work/models/eval_cache/home", "-e", "HF_HOME=/hf", "-e", "HF_HUB_OFFLINE=1",
           "-v", f"{HF_HOME}:/hf", "-v", f"{ROOT}:/work", "-w", "/work",
           *ENGINES[m.get("engine", "vllm")], "--name", name, "--model", model_arg,
           "--metrics", ",".join(todo), "--vllm", json.dumps(m.get("vllm", {}))]
    for k, v in settings.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    log = CACHE / name / "vllm.log"
    print(f"== {name}: running {todo} (log: {log.relative_to(ROOT)})", flush=True)
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"\n\n### {time.ctime()} {' '.join(cmd)}\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"   exit {rc} after {time.time() - t0:.0f}s", flush=True)
    if rc != 0:
        print("   last log lines:\n   " + "\n   ".join(log.read_text().splitlines()[-15:]))


def weights_gib(name: str) -> float | None:
    log = CACHE / name / "vllm.log"
    if not log.exists():
        return None
    hits = re.findall(r"Model loading took ([\d.]+) GiB", log.read_text())
    return float(hits[-1]) if hits else None


# ---------------------------------------------------------------- comparing
def kl_vs_ref(ref: dict, mod: dict, k: int) -> dict:
    """Top-k approximation of KL(P_ref || Q_model) at every position.
    Over the reference's top-k tokens S:  KL ≈ Σ_{v∈S} p_v (log p_v − log q_v).
    If v is missing from the model's own top-k list, log q_v is replaced by the model's k-th logprob
    (an upper bound on q_v, so that term is slightly underestimated). The reference mass outside S is ignored."""
    ids_r, lp_r = ref["ids"][..., :k], ref["lps"][..., :k]
    ids_m, lp_m = mod["ids"][..., :k], mod["lps"][..., :k]
    n, L, _ = ids_r.shape
    kl = np.zeros((n, L))
    miss_mass = np.zeros((n, L))
    for i in range(n):
        match = ids_r[i][:, :, None] == ids_m[i][:, None, :]          # [L, k, k]
        found = match.any(-1)
        q = np.where(found, (np.where(match, lp_m[i][:, None, :], 0.0)).sum(-1), lp_m[i][:, -1:])
        p = np.exp(lp_r[i])
        kl[i] = (p * (lp_r[i] - q)).sum(-1)
        miss_mass[i] = (p * ~found).sum(-1)
    covered = np.exp(lp_r).sum(-1)
    flat = kl.ravel()
    return {"kl_mean": float(flat.mean()), "kl_p99": float(np.percentile(flat, 99)), "kl_max": float(flat.max()),
            "top1_agree": float((ids_r[..., 0] == ids_m[..., 0]).mean()),
            "ref_mass_in_topk": float(covered.mean()), "mass_missing_in_model_topk": float(miss_mass.mean())}


def ci95(p: float, n: int) -> float:
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)


def paired(ref: list[int], mod: list[int]) -> dict:
    a, b = np.array(ref), np.array(mod)
    d = b - a
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return {"diff": float(d.mean()), "ci95": float(1.96 * se),
            "ref_right_model_wrong": int(((a == 1) & (b == 0)).sum()),
            "ref_wrong_model_right": int(((a == 0) & (b == 1)).sum())}


def load_npz(name: str):
    f = CACHE / name / "topk.npz"
    return dict(np.load(f)) if f.exists() else None


def compare(cfg: dict):
    RAW.mkdir(parents=True, exist_ok=True)
    ref_name = cfg["reference"]
    ref_w = json.loads((CACHE / ref_name / "worker.json").read_text())
    ref_np = load_npz(ref_name)
    k_main = cfg.get("settings", {}).get("k", 100)
    rows, prow, crow = [], [], []
    for m in cfg["models"]:
        name = m["name"]
        wj = CACHE / name / "worker.json"
        if not wj.exists():
            continue
        w = json.loads(wj.read_text())
        raw = {"name": name, "path": m["path"], "checkpoint_gb": checkpoint_gb(m["path"]),
               "weights_gib_vllm": weights_gib(name), **{k: w.get(k) for k in ("versions", "load_seconds", "vllm_kwargs")}}
        npz = load_npz(name)
        if npz is not None:
            raw["perplexity"] = float(math.exp(-npz["actual"].mean()))
            if ref_np is not None and name != ref_name:
                raw["kl"] = kl_vs_ref(ref_np, npz, k_main)
                raw["kl_k20"] = kl_vs_ref(ref_np, npz, 20)["kl_mean"]
        for t in ("gsm8k", "mmlu"):
            if t in w:
                raw[t] = w[t]
                if name != ref_name and t in ref_w:
                    raw[t + "_paired"] = paired(ref_w[t]["correct"], w[t]["correct"])
        if "speed" in w:
            raw["speed"] = w["speed"]
        (RAW / f"{name}.json").write_text(json.dumps(raw, indent=1))

        wg = raw["weights_gib_vllm"]
        sp = raw.get("speed", {})
        kl = raw.get("kl", {})
        bound = BW_GBS / (wg * 1.0737 - EMBED_GB) if wg else None  # GiB -> GB, minus the embedding table
        rows.append({
            "model": name,
            "checkpoint GB": f"{raw['checkpoint_gb']:.1f}" if raw["checkpoint_gb"] else "-",
            "weights in vLLM GiB": f"{wg:.1f}" if wg else "-",
            "KL vs BF16 (mean)": f"{kl['kl_mean']:.4f}" if kl else ("ref" if name == ref_name else "-"),
            "KL p99": f"{kl['kl_p99']:.3f}" if kl else "-",
            "top-1 agree": f"{100 * kl['top1_agree']:.1f}%" if kl else "-",
            "perplexity": f"{raw['perplexity']:.3f}" if "perplexity" in raw else "-",
            "GSM8K": f"{100 * raw['gsm8k']['accuracy']:.1f} ± {100 * ci95(raw['gsm8k']['accuracy'], raw['gsm8k']['n']):.1f}" if "gsm8k" in raw else "-",
            "MMLU": f"{100 * raw['mmlu']['accuracy']:.1f} ± {100 * ci95(raw['mmlu']['accuracy'], raw['mmlu']['n']):.1f}" if "mmlu" in raw else "-",
            "decode tok/s (1 user)": f"{sp['decode_tok_s_single']:.1f}" if sp else "-",
            "bound tok/s (BW / bytes per token)": f"{bound:.1f}" if bound else "-",
            "tok/s @8": f"{sp['throughput_tok_s_c8']:.0f}" if sp else "-",
            "tok/s @32": f"{sp['throughput_tok_s_c32']:.0f}" if sp else "-",
            "TTFT ms": f"{sp['ttft_ms']:.0f}" if sp else "-",
        })
        for t in ("gsm8k", "mmlu"):
            pk = raw.get(t + "_paired")
            if pk:
                prow.append({"model": name, "task": t, "n": raw[t]["n"],
                             "accuracy": f"{100 * raw[t]['accuracy']:.1f}%",
                             "vs BF16 (paired)": f"{100 * pk['diff']:+.1f} ± {100 * pk['ci95']:.1f} pts",
                             "BF16 right, model wrong": pk["ref_right_model_wrong"],
                             "BF16 wrong, model right": pk["ref_wrong_model_right"]})
        crow.append({"model": name, "load s": w.get("load_seconds"),
                     "logprobs s": w.get("logprobs", {}).get("seconds_total"),
                     "GSM8K s": w.get("gsm8k", {}).get("seconds"),
                     "MMLU s": w.get("mmlu", {}).get("seconds"),
                     "speed s": w.get("speed", {}).get("seconds")})
    save_table(rows, RES / "comparison", f"Qwen3-8B variants vs {ref_name} (k={k_main} for KL)")
    if prow:
        save_table(prow, RES / "paired", "Task accuracy vs BF16 on the same questions (paired 95% CI)")
    save_table(crow, RES / "cost", "Seconds per metric per model (GB10, vLLM in a container)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "models.json"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--out", help="results folder (default: this lesson's results/); lessons 20-21 pass their own")
    args = ap.parse_args()
    if args.out:
        global RES, RAW
        RES = pathlib.Path(args.out).resolve()
        RAW = RES / "raw"
    cfg = json.loads(pathlib.Path(args.config).read_text())
    # The reference runs first: it also builds the shared token set.
    models = sorted(cfg["models"], key=lambda m: m["name"] != cfg["reference"])
    if not args.compare_only:
        for m in models:
            if args.only and m["name"] not in args.only:
                continue
            run_model(m, cfg.get("settings", {}))
    compare(cfg)


if __name__ == "__main__":
    main()
