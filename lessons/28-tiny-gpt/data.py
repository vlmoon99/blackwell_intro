"""Lesson 28: download TinyStories (short children's stories written by GPT-4, Eldan & Li 2023) as raw bytes.

Standard library only. Files land in models/tinystories/ (gitignored):
  train.bin  the first TRAIN_MB megabytes of TinyStoriesV2-GPT4-train.txt (an HTTP Range request, not 2.2 GB)
  val.bin    the whole validation file (~22 MB)
Byte-level tokens: one byte = one token, so the .bin files are the token ids already.
"""
from __future__ import annotations

import pathlib
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
DIR = ROOT / "models" / "tinystories"
BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train.bin": ("TinyStoriesV2-GPT4-train.txt", 300), "val.bin": ("TinyStoriesV2-GPT4-valid.txt", None)}


def fetch(name: str, src: str, mb: int | None):
    out = DIR / name
    if out.exists():
        return out
    DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(BASE + src)
    if mb:
        req.add_header("Range", f"bytes=0-{mb * 2**20 - 1}")
    print(f"downloading {src}{f' (first {mb} MB)' if mb else ''} ...", flush=True)
    tmp = out.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    tmp.rename(out)
    return out


def load(split: str) -> np.memmap:
    name = f"{split}.bin"
    fetch(name, *FILES[name])
    return np.memmap(DIR / name, dtype=np.uint8, mode="r")


if __name__ == "__main__":
    for s in ("train", "val"):
        d = load(s)
        print(s, f"{len(d) / 1e6:.1f} M bytes:", bytes(d[:200]).decode("utf-8", "replace").replace("\n", " ")[:120])
