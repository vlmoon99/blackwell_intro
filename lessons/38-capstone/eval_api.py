"""Lesson 38: lesson 19's tasks through a running OpenAI-compatible server (works for any engine and any number
of Sparks behind it). Standard library only.

    python3 lessons/38-capstone/eval_api.py --url http://127.0.0.1:8360 --label moe-tp2 --model <served model>

  gsm8k     first 500 test questions, chat, greedy, thinking off, answer after '####'   (as lesson 19)
  mmlu      20 per subject (1,140), one token, letter with the highest logprob among A-D in the top 20
            (the API returns at most 20; lesson 19 used 100: a question with no letter in the top 20 counts wrong)
  logprobs  top-20 prompt logprobs on 16 × 1,024 wikitext tokens (tokenized by the server), kept to compare
            two servers of the same model (e.g. one Spark vs two) with KL divergence
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pathlib
import re
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "models/eval_cache/data"
OUT = pathlib.Path(__file__).resolve().parent / "results/raw"
BIG = pathlib.Path(__file__).resolve().parent / "build"          # gitignored: the logprobs are ~9 MB per model


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(base, model, text, **kw):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}, **kw}
    return post(f"{base}/v1/chat/completions", body)


def gsm8k_extract(t):
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", t)
    s = m.group(1) if m else (re.findall(r"-?[\d,]*\.?\d+", t) or [None])[-1]
    try:
        return float(s.replace(",", "")) if s else None
    except ValueError:
        return None


def run_gsm8k(base, model, n, workers=32):
    qs = json.loads((DATA / "gsm8k_test.json").read_text())[:n]

    def one(q):
        r = chat(base, model, q["question"] + "\n\nSolve it step by step. On the last line write the final answer "
                 "as '#### <number>'.", max_tokens=1024)
        p = gsm8k_extract(r["choices"][0]["message"]["content"] or "")
        gold = float(q["answer"].split("####")[-1].strip().replace(",", ""))
        return int(p is not None and abs(p - gold) < 1e-6), r["usage"]["completion_tokens"]
    t = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, qs))
    return {"n": len(qs), "correct": [c for c, _ in res], "accuracy": sum(c for c, _ in res) / len(qs),
            "generated_tokens": sum(k for _, k in res), "seconds": round(time.time() - t, 1)}


def run_mmlu(base, model, workers=32):
    qs = json.loads((DATA / "mmlu_test.json").read_text())
    L = "ABCD"

    def one(q):
        body = "\n".join(f"{L[i]}. {c}" for i, c in enumerate(q["choices"]))
        r = chat(base, model, f"The following is a multiple choice question about {q['subject'].replace('_', ' ')}.\n\n"
                 f"{q['question']}\n{body}\n\nAnswer with the letter only.", max_tokens=1, logprobs=True, top_logprobs=20)
        top = {}
        for t in r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:   # "A" and " A" both count as A:
            k = t["token"].strip()                                             # keep the higher logprob
            top[k] = max(top.get(k, -1e9), t["logprob"])
        scores = [top.get(c, -1e9) for c in L]
        if max(scores) == -1e9:
            return 0, 1
        return int(scores.index(max(scores)) == q["answer"]), 0
    t = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, qs))
    return {"n": len(qs), "correct": [c for c, _ in res], "accuracy": sum(c for c, _ in res) / len(qs),
            "no_letter_in_top20": sum(m for _, m in res), "seconds": round(time.time() - t, 1)}


def run_logprobs(base, model, n_seq=16, seq_len=1024):
    text = "".join(json.loads((DATA / "wikitext2_test.json").read_text()))[:400_000]
    ids = post(f"{base}/tokenize", {"model": model, "prompt": text, "add_special_tokens": False})["tokens"]
    seqs = [ids[i * seq_len:(i + 1) * seq_len] for i in range(n_seq)]
    out = []
    for s in seqs:
        r = post(f"{base}/v1/completions", {"model": model, "prompt": s, "max_tokens": 1, "temperature": 0.0,
                                            "prompt_logprobs": 20})
        pl = r["choices"][0]["prompt_logprobs"]
        out.append([{k: v["logprob"] for k, v in p.items()} if p else None for p in pl])
    return {"n_seq": n_seq, "seq_len": seq_len, "token_ids": seqs, "top20": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gsm8k-n", type=int, default=500)
    ap.add_argument("--only", default="logprobs,mmlu,gsm8k", help="metrics to (re)run; others are kept from the file")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{args.label}.quality.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    res.update({"label": args.label, "model": args.model})
    for name, fn in (("logprobs", lambda: run_logprobs(args.url, args.model)),
                     ("mmlu", lambda: run_mmlu(args.url, args.model)),
                     ("gsm8k", lambda: run_gsm8k(args.url, args.model, args.gsm8k_n))):
        if name not in args.only.split(","):
            continue
        t = time.time()
        res[name] = fn()
        print(f"[{args.label}] {name} done in {time.time() - t:.0f}s"
              + (f": {100 * res[name]['accuracy']:.1f}%" if "accuracy" in res[name] else ""), flush=True)
        if "logprobs" in res:
            BIG.mkdir(exist_ok=True)
            (BIG / f"{args.label}.logprobs.json").write_text(json.dumps(res.pop("logprobs")))
        f.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
