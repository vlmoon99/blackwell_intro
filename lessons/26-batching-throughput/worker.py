"""Lesson 26 · Step 2 (runs INSIDE the vLLM container, one model/config per process). Started by run.py.

  curve         N users at once (N = 1 ... 256): 512-token prompts, 256 new tokens each, ignore_eos.
                Prefill and decode are timed separately: a run with max_tokens=1 gives the time to the first
                token of the whole batch, a run with 256 tokens the total; the difference is 255 decode steps.
  interference  16 users decoding, then one 4,096-token prompt arrives. The engine is stepped by hand and
                every step is timed: how long do the 16 users stall while the newcomer's prompt is prefilled?
                max_num_batched_tokens caps the tokens per step, so it decides how the prompt is chunked.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # engine core in-process: one step() = one step

import numpy as np
from vllm import LLM, SamplingParams, TokensPrompt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def prompts(n: int, length: int, seed: int) -> list[TokensPrompt]:
    rng = np.random.default_rng(seed)   # random ids: no two prompts share a prefix
    return [TokensPrompt(prompt_token_ids=rng.integers(1000, 150000, length).tolist()) for _ in range(n)]


def curve(llm: LLM, users: list[int], prompt_len: int, gen: int) -> list[dict]:
    rows = []
    llm.generate(prompts(4, prompt_len, 999), SamplingParams(max_tokens=16, ignore_eos=True), use_tqdm=False)  # warm-up
    for i, n in enumerate(users):
        p = prompts(n, prompt_len, i)
        t0 = time.perf_counter()
        llm.generate(p, SamplingParams(max_tokens=1, ignore_eos=True, temperature=0), use_tqdm=False)
        t_first = time.perf_counter() - t0
        p = prompts(n, prompt_len, 100 + i)   # fresh prompts: nothing cached from the first run
        t0 = time.perf_counter()
        llm.generate(p, SamplingParams(max_tokens=gen, ignore_eos=True, temperature=0), use_tqdm=False)
        t_all = time.perf_counter() - t0
        t_dec = max(t_all - t_first, 1e-9)
        rows.append({"users": n, "prompt": prompt_len, "new tokens": gen,
                     "time to first token, whole batch (s)": round(t_first, 3), "total (s)": round(t_all, 3),
                     "decode step ms": round(t_dec / (gen - 1) * 1e3, 2),
                     "decode tok/s per user": round((gen - 1) / t_dec, 2),
                     "decode tok/s all users": round(n * (gen - 1) / t_dec, 1),
                     "tok/s all users incl. prefill": round(n * gen / t_all, 1)})
        print("ROW", json.dumps(rows[-1]), flush=True)
    return rows


def interference(llm: LLM, n_users: int, long_len: int, inject_at: int, steps: int) -> dict:
    eng = llm.llm_engine
    sp = SamplingParams(max_tokens=steps + 50, ignore_eos=True, temperature=0)
    for i, p in enumerate(prompts(n_users, 128, 7)):
        eng.add_request(f"u{i}", p, sp)
    times, decoded, long_first = [], [], None
    for s in range(steps):
        if s == inject_at:
            eng.add_request("long", prompts(1, long_len, 8)[0], SamplingParams(max_tokens=16, ignore_eos=True))
        t0 = time.perf_counter()
        outs = eng.step()
        times.append((time.perf_counter() - t0) * 1e3)
        decoded.append(sum(1 for o in outs if o.request_id.startswith("u")))
        if long_first is None and any(o.request_id.startswith("long") and o.outputs and o.outputs[0].token_ids for o in outs):
            long_first = s
    before = times[inject_at - 40:inject_at]
    after = times[inject_at:(long_first or inject_at) + 1]
    return {"users decoding": n_users, "long prompt": long_len, "inject at step": inject_at,
            "median step ms before": round(statistics.median(before), 1),
            "longest step ms while prefilling": round(max(after), 1),
            "steps until the long prompt's first token": (long_first - inject_at) if long_first is not None else None,
            "ms until the long prompt's first token": round(sum(after), 1),
            "step ms": [round(t, 2) for t in times], "decode outputs per step": decoded}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["curve", "interference"], required=True)
    ap.add_argument("--users", default="1,2,4,8,16,32,64,128,256")
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    ap.add_argument("--max-batched-tokens", type=int, default=None)
    ap.add_argument("--long-len", type=int, default=4096)
    ap.add_argument("--out", default="lessons/26-batching-throughput/results/raw", help="relative to the repo root")
    args = ap.parse_args()

    kw = dict(model=args.model, gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=False, seed=0,
              max_num_seqs=256)
    if args.mode == "curve":
        kw["max_model_len"] = 2048
    else:
        kw.update(max_model_len=8192, max_num_batched_tokens=args.max_batched_tokens or 8192)
    t0 = time.time()
    llm = LLM(**kw)
    load_s = time.time() - t0
    out = {"name": args.name, "model": args.model, "mode": args.mode, "vllm_kwargs": kw, "load s": round(load_s, 1)}
    if args.mode == "curve":
        out["rows"] = curve(llm, [int(u) for u in args.users.split(",")], args.prompt_len, args.gen)
    else:
        out["result"] = interference(llm, 16, args.long_len, inject_at=60, steps=160)
        print("RESULT", json.dumps({k: v for k, v in out["result"].items() if not isinstance(v, list)}), flush=True)
    raw = ROOT / args.out
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{args.name}.json").write_text(json.dumps(out, indent=1))
    os._exit(0)


if __name__ == "__main__":
    main()
