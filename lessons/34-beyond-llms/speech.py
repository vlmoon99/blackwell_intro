"""Lesson 34 · (c) Speech to text: Whisper large-v3-turbo on 73 LibriSpeech clips.

    python3 lessons/34-beyond-llms/speech.py            # inside bi-beyond (run.sh), ~2 min
    python3 lessons/34-beyond-llms/speech.py --smoke    # 4 clips, nothing kept

Whisper is an encoder-decoder transformer: the encoder reads 30 s of audio as a log-mel spectrogram
(128 x 3000) in one compute-heavy pass, then a small decoder writes the text token by token, like an LLM.
"turbo" keeps the 32-layer encoder of large-v3 but cuts the decoder from 32 layers to 4: decoding was the slow part.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

RES = pathlib.Path(__file__).resolve().parent / "results"
AUDIO = ROOT / "models" / "beyond" / "librispeech"
MODEL = "openai/whisper-large-v3-turbo"


def norm(t: str) -> list[str]:
    return re.sub(r"[^A-Z' ]+", " ", t.upper().replace("-", " ")).split()


def wer(ref: list[str], hyp: list[str]) -> int:
    """Word-level edit distance (substitutions + insertions + deletions)."""
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    idx = json.loads((AUDIO / "index.json").read_text())[: 4 if a.smoke else None]
    clips = [sf.read(AUDIO / x["file"], dtype="float32")[0] for x in idx]
    secs = sum(len(c) for c in clips) / 16000
    proc = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()

    @torch.no_grad()
    def run(batch):
        texts, t_enc = [], 0.0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(clips), batch):
            feats = proc(clips[i:i + batch], sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.bfloat16)
            torch.cuda.synchronize(); te = time.perf_counter()
            model.model.encoder(feats)                     # timed separately: the encoder's share
            torch.cuda.synchronize(); t_enc += time.perf_counter() - te
            ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=160)
            texts += proc.batch_decode(ids, skip_special_tokens=True)
        torch.cuda.synchronize()
        total = time.perf_counter() - t0 - t_enc           # generate() runs the encoder again: don't count twice
        return texts, total, t_enc

    run(4)   # warm-up
    rows = []
    for batch in ([1, 16] if not a.smoke else [4]):
        texts, total, t_enc = run(batch)
        errs = sum(wer(norm(x["text"]), norm(t)) for x, t in zip(idx, texts))
        words = sum(len(norm(x["text"])) for x in idx)
        rows.append({"batch": batch, "clips": len(idx), "audio s": secs, "wall s": total,
                     "x real time": secs / total, "encoder %": 100 * t_enc / total, "WER %": 100 * errs / words})
        print(rows[-1], flush=True)
    if not a.smoke:
        RES.mkdir(exist_ok=True)
        save_table(rows, RES / "speech", f"{MODEL} on {len(idx)} LibriSpeech dev-clean clips (BF16)", floatfmt=".2f")
        (RES / "speech_samples.md").write_text("\n".join(f"- ref: {x['text']}\n  hyp: {t}" for x, t in list(zip(idx, texts))[:5]))


if __name__ == "__main__":
    main()
