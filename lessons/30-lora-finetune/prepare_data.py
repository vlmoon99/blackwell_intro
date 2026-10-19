"""Lesson 30 · Step 1: the task data (standard library only).

BANKING77: 13,083 customer-support messages, each labelled with one of 77 intents ("card_arrival",
"exchange_rate", ...). Original dataset: PolyAI/banking77 (Casanueva et al., 2020, CC-BY-4.0); we read the
parquet mirror mteb/banking77 through the Hugging Face datasets-server JSON API.

Writes models/banking77/{train,val,test}.json (gitignored): train 9,993 minus 500 held out as val, test 3,076.
    uv run -q lessons/30-lora-finetune/prepare_data.py
"""
from __future__ import annotations

import json
import pathlib
import random
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "banking77"
API = "https://datasets-server.huggingface.co/rows"


def rows(split: str) -> list[dict]:
    out, off = [], 0
    while True:
        q = urllib.parse.urlencode({"dataset": "mteb/banking77", "config": "default", "split": split,
                                    "offset": off, "length": 100})
        for i in range(8):
            try:
                with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                    d = json.load(r)
                break
            except Exception as e:
                print(f"  retry ({e})")
                time.sleep(min(60, 2 ** i))
        else:
            raise RuntimeError("datasets-server unreachable")
        out += [{"text": r["row"]["text"], "label": r["row"]["label_text"]} for r in d["rows"]]
        off += 100
        time.sleep(0.5)              # be polite: the API rate-limits bursts (HTTP 429)
        if off >= d["num_rows_total"]:
            return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, test = rows("train"), rows("test")
    random.Random(0).shuffle(train)
    val, train = train[:500], train[500:]
    labels = sorted({r["label"] for r in train + test})
    assert len(labels) == 77, len(labels)
    for name, data in (("train", train), ("val", val), ("test", test)):
        (OUT / f"{name}.json").write_text(json.dumps(data))
    (OUT / "labels.json").write_text(json.dumps(labels))
    print(f"train {len(train)}, val {len(val)}, test {len(test)}, labels {len(labels)} -> {OUT}")


if __name__ == "__main__":
    main()
