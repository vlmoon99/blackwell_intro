"""Lesson 32: training text for QAT and distillation. One shard of C4 (web text, ~45k documents, ~40 MB):
generic, and a different domain from the wikitext that lessons 19-21 measure KL on, so recovering KL there
can't come from training on the test domain.

    uv run -q --with transformers lessons/32-qat-distillation/data.py      # ~1 min, standard-library download
"""
from __future__ import annotations

import gzip
import json
import pathlib
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
DIR = ROOT / "models" / "qat_data"
URL = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
SEQ = 1024


def tokens(tokenizer_id: str = "Qwen/Qwen3-8B", max_tokens: int = 8_000_000) -> np.ndarray:
    """[n_rows, SEQ] int32: documents joined with the end-of-text token, cut into rows of SEQ tokens.
    The last 64 rows are held out (validation loss)."""
    out = DIR / f"c4_{tokenizer_id.split('/')[-1]}_{SEQ}.npy"
    if out.exists():
        return np.load(out)
    from transformers import AutoTokenizer
    DIR.mkdir(parents=True, exist_ok=True)
    gz = DIR / URL.rsplit("/", 1)[-1]
    if not gz.exists():
        urllib.request.urlretrieve(URL, gz)
    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    ids: list[int] = []
    with gzip.open(gz, "rt") as f:
        for line in f:
            ids += tok(json.loads(line)["text"], add_special_tokens=False)["input_ids"] + [eot]
            if len(ids) >= max_tokens:
                break
    n = len(ids) // SEQ
    arr = np.array(ids[: n * SEQ], dtype=np.int32).reshape(n, SEQ)
    np.save(out, arr)
    return arr


if __name__ == "__main__":
    a = tokens()
    print(f"{a.shape[0]} rows x {SEQ} tokens = {a.size / 1e6:.1f} M tokens")
