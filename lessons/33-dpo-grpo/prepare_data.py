"""Lesson 33 · Step 1: download the data (standard library only, via the Hugging Face datasets-server API).

  - UltraFeedback (binarized): prompt + a chosen and a rejected answer, rated by GPT-4. For DPO.
    Kept: pairs whose ratings differ by >= 1 point and that are short enough for a small model (< 2,500 chars).
  - GSM8K train: grade-school maths with a numeric answer after '####'. For GRPO (the reward checks the number).
    The test split (held out) comes from lesson 19's data: models/eval_cache/data/gsm8k_test.json.

    uv run -q lessons/33-dpo-grpo/prepare_data.py          # ~1 min, ~10 MB in models/rl_data/
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "models" / "rl_data"
API = "https://datasets-server.huggingface.co"
MAX_CHARS = 2500


def get_json(url: str, tries: int = 8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # flaky networks: back off and retry
            print(f"  retry in {min(60, 2 ** i)}s ({type(e).__name__}: {e})")
            time.sleep(min(60, 2 ** i))
    raise RuntimeError(f"failed: {url}")


def rows(dataset: str, config: str, split: str, limit: int):
    out, offset = [], 0
    while len(out) < limit:
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                    "offset": offset, "length": 100})
        page = get_json(f"{API}/rows?{q}")
        batch = [r["row"] for r in page["rows"]]
        if not batch:
            break
        out += batch
        offset += len(batch)
    return out[:limit]


def pairs(split: str, want: int, scan: int):
    kept = []
    for r in rows("HuggingFaceH4/ultrafeedback_binarized", "default", split, scan):
        c, j = r["chosen"][-1]["content"], r["rejected"][-1]["content"]
        if float(r["score_chosen"]) - float(r["score_rejected"]) < 1:
            continue
        if len(r["prompt"]) + max(len(c), len(j)) > MAX_CHARS:
            continue
        kept.append({"prompt": r["prompt"], "chosen": c, "rejected": j,
                     "score_chosen": float(r["score_chosen"]), "score_rejected": float(r["score_rejected"])})
        if len(kept) >= want:
            break
    return kept


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    jobs = {
        "dpo_train.json": lambda: pairs("train_prefs", 2000, 6000),
        "dpo_test.json": lambda: pairs("test_prefs", 300, 2000),
        "gsm8k_train.json": lambda: [{"question": r["question"], "answer": r["answer"]}
                                     for r in rows("openai/gsm8k", "main", "train", 7473)],
    }
    for name, fn in jobs.items():
        f = DATA / name
        if not f.exists():
            print(f"{name} ...", flush=True)
            f.write_text(json.dumps(fn()))
        print(f"{name:18s} {len(json.loads(f.read_text())):5d} rows")


if __name__ == "__main__":
    main()
