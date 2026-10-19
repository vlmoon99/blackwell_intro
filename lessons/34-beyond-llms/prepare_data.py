"""Lesson 34 · Step 1: data (standard library only; ~10 MB in models/beyond/).

  - SciFact (BEIR / MTEB): 5,183 scientific abstracts, 300 test claims, and which abstracts support or refute
    each claim. A small, real retrieval benchmark for the embedding models.
  - LibriSpeech (dev-clean, 73-clip sample): English audiobook speech with exact transcripts, 16 kHz FLAC.

    uv run -q lessons/34-beyond-llms/prepare_data.py
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "models" / "beyond"
API = "https://datasets-server.huggingface.co"


def get(url: str, tries: int = 8, raw: bool = False):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read() if raw else json.load(r)
        except Exception as e:
            print(f"  retry in {min(60, 2 ** i)}s ({type(e).__name__})")
            time.sleep(min(60, 2 ** i))
    raise RuntimeError(f"failed: {url}")


def rows(dataset: str, config: str, split: str):
    out, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 100})
        page = get(f"{API}/rows?{q}")
        batch = [r["row"] for r in page["rows"]]
        out += batch
        offset += len(batch)
        if not batch or offset >= page.get("num_rows_total", 0):
            return out


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    f = DATA / "scifact.json"
    if not f.exists():
        print("SciFact ...", flush=True)
        corpus = rows("mteb/scifact", "corpus", "corpus")
        queries = rows("mteb/scifact", "queries", "queries")
        qrels = rows("mteb/scifact", "default", "test")
        f.write_text(json.dumps({"corpus": [{"id": str(d["_id"]), "text": (d.get("title", "") + ". " + d["text"]).strip(". ")}
                                            for d in corpus],
                                 "queries": {str(q["_id"]): q["text"] for q in queries},
                                 "qrels": [{"query": str(r["query-id"]), "doc": str(r["corpus-id"]), "score": int(r["score"])}
                                           for r in qrels]}))
    d = json.loads(f.read_text())
    print(f"scifact: {len(d['corpus'])} docs, {len({r['query'] for r in d['qrels']})} test queries")

    audio = DATA / "librispeech"
    if not (audio / "index.json").exists():
        print("LibriSpeech sample ...", flush=True)
        audio.mkdir(exist_ok=True)
        idx = []
        for r in rows("hf-internal-testing/librispeech_asr_dummy", "clean", "validation"):
            name = f"{r['id']}.flac"
            (audio / name).write_bytes(get(r["audio"][0]["src"], raw=True))
            idx.append({"file": name, "text": r["text"]})
        (audio / "index.json").write_text(json.dumps(idx, indent=1))
    print(f"librispeech: {len(json.loads((audio / 'index.json').read_text()))} clips")


if __name__ == "__main__":
    main()
