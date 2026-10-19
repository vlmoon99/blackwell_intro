"""Lesson 25: one benchmark client for every engine (OpenAI-compatible /v1/completions, streaming).
Standard library only, so it runs anywhere:

    python3 lessons/25-serving-engines/bench.py --url http://127.0.0.1:8250 --label vllm-bf16 --out results/raw

For each concurrency level (1, 8, 32 users) it starts that many requests at once, each with the same
~512-token prompt and exactly 256 output tokens (greedy, ignore_eos), and measures from the client side:
  TTFT   time to first token          (prefill + queueing)
  ITL    inter-token latency           (time between streamed tokens, median and p99)
  per-user tok/s  = (tokens - 1) / (last token time - first token time)
  total tok/s     = all tokens of all users / wall time of the round
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import threading
import time
import urllib.request

PARA = ("The history of computing hardware covers the developments from early simple devices to aid calculation "
        "to modern day computers. The first aids to computation were purely mechanical devices which required the "
        "operator to set up the initial values of an elementary arithmetic operation, then manipulate the device to "
        "obtain the result. Later, computers represented numbers in a continuous form, for instance distance along "
        "a scale, rotation of a shaft, or a voltage. Numbers could also be represented in the form of digits, "
        "automatically manipulated by a mechanism. ")
PROMPT = (PARA * 6) + "\nContinue this history in detail:"   # ~520 tokens with the Qwen3 tokenizer
MAX_TOKENS = 256


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def one_request(base, model, res, i, barrier):
    body = json.dumps({"model": model, "prompt": PROMPT, "max_tokens": MAX_TOKENS, "temperature": 0.0,
                       "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(base + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    barrier.wait()
    t0 = time.perf_counter()
    stamps, usage = [], None
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("text"):
                        stamps.append(time.perf_counter() - t0)
        res[i] = {"stamps": stamps, "usage": usage, "error": None}
    except Exception as e:  # keep going: one failed request shouldn't hide the others
        res[i] = {"stamps": stamps, "usage": usage, "error": repr(e)}


def round_at(base, model, users):
    res = [None] * users
    barrier = threading.Barrier(users + 1)
    ts = [threading.Thread(target=one_request, args=(base, model, res, i, barrier)) for i in range(users)]
    for t in ts:
        t.start()
    barrier.wait()
    t0 = time.perf_counter()
    for t in ts:
        t.join()
    wall = time.perf_counter() - t0
    ok = [r for r in res if r and not r["error"] and len(r["stamps"]) > 1]
    # tokens: the server's own count if it reports usage, else the number of streamed chunks
    toks = [(r["usage"] or {}).get("completion_tokens") or len(r["stamps"]) for r in ok]
    itl = [b - a for r in ok for a, b in zip(r["stamps"], r["stamps"][1:])]
    per_user = [(n - 1) / (r["stamps"][-1] - r["stamps"][0]) for r, n in zip(ok, toks) if r["stamps"][-1] > r["stamps"][0]]
    return {"users": users, "ok": len(ok), "errors": [r["error"] for r in res if r and r["error"]][:3],
            "tokens per request": statistics.median(toks) if toks else None,
            "chunks per request": statistics.median(len(r["stamps"]) for r in ok) if ok else None,
            "TTFT ms (median)": 1e3 * statistics.median(r["stamps"][0] for r in ok) if ok else None,
            "ITL ms (median)": 1e3 * statistics.median(itl) if itl else None,
            "ITL ms (p99)": 1e3 * sorted(itl)[int(0.99 * (len(itl) - 1))] if itl else None,
            "per-user tok/s": statistics.median(per_user) if per_user else None,
            "total tok/s": sum(toks) / wall if toks else None, "wall s": wall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent / "results/raw"))
    ap.add_argument("--users", default="1,8,32")
    ap.add_argument("--meta", default="{}", help="extra JSON stored with the result (engine, format, version)")
    args = ap.parse_args()
    model = get(args.url + "/v1/models")["data"][0]["id"]
    round_at(args.url, model, 2)                   # warm-up (CUDA graphs, autotuning, first-request costs)
    rows = []
    for u in map(int, args.users.split(",")):
        rows.append(round_at(args.url, model, u))
        print(json.dumps({"label": args.label, **rows[-1]}), flush=True)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.label}.json").write_text(json.dumps({"label": args.label, "model": model,
                                                        **json.loads(args.meta), "rounds": rows}, indent=1))


if __name__ == "__main__":
    main()
