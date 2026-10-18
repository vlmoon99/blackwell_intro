"""Lesson 19 · Step 1: download the evaluation data (standard library only).

Fetches three public datasets through the Hugging Face datasets-server JSON API and stores them in
models/eval_cache/data/ (gitignored):
  - wikitext-2-raw-v1 test  -> text for KL divergence and perplexity
  - GSM8K main test         -> grade-school maths, answer after '####'
  - MMLU test, first N questions of every subject -> 4-choice knowledge questions

Run once:  uv run -q lessons/19-eval-harness/prepare_data.py
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "models" / "eval_cache" / "data"
API = "https://datasets-server.huggingface.co"
MMLU_PER_SUBJECT = 20


def get_json(url: str, tries: int = 8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # flaky networks: back off and retry
            wait = min(60, 2 ** i)
            print(f"  retry in {wait}s ({type(e).__name__}: {e})")
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def rows(dataset: str, config: str, split: str, limit: int | None = None) -> list[dict]:
    out, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                    "offset": offset, "length": 100})
        page = get_json(f"{API}/rows?{q}")
        batch = [r["row"] for r in page["rows"]]
        out += batch
        offset += len(batch)
        total = page.get("num_rows_total", offset)
        if not batch or offset >= total or (limit and offset >= limit):
            return out[:limit] if limit else out


def revision(dataset: str) -> str:
    return get_json(f"https://huggingface.co/api/datasets/{dataset}").get("sha", "?")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    meta = {}

    f = DATA / "wikitext2_test.json"
    if not f.exists():
        print("wikitext-2 test ...")
        r = rows("Salesforce/wikitext", "wikitext-2-raw-v1", "test")
        f.write_text(json.dumps([x["text"] for x in r]))
    meta["wikitext"] = {"dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1", "split": "test",
                        "revision": revision("Salesforce/wikitext")}

    f = DATA / "gsm8k_test.json"
    if not f.exists():
        print("GSM8K test ...")
        r = rows("openai/gsm8k", "main", "test")
        f.write_text(json.dumps([{"question": x["question"], "answer": x["answer"]} for x in r]))
    meta["gsm8k"] = {"dataset": "openai/gsm8k", "config": "main", "split": "test",
                     "revision": revision("openai/gsm8k")}

    f = DATA / "mmlu_test.json"
    if not f.exists():
        info = get_json(f"{API}/splits?dataset=cais/mmlu")
        subjects = sorted({s["config"] for s in info["splits"]} - {"all", "auxiliary_train"})
        print(f"MMLU: {len(subjects)} subjects x {MMLU_PER_SUBJECT} questions ...")
        out = []
        for s in subjects:
            for x in rows("cais/mmlu", s, "test", limit=MMLU_PER_SUBJECT):
                out.append({"subject": s, "question": x["question"], "choices": x["choices"], "answer": x["answer"]})
        f.write_text(json.dumps(out))
    meta["mmlu"] = {"dataset": "cais/mmlu", "split": "test", "per_subject": MMLU_PER_SUBJECT,
                    "revision": revision("cais/mmlu")}

    (DATA / "sources.json").write_text(json.dumps(meta, indent=2))
    for p in sorted(DATA.glob("*.json")):
        print(f"{p.name:22s} {p.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
