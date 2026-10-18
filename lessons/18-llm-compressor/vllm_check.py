"""Lesson 18: load one checkpoint in vLLM, answer 3 fixed prompts, and time single-stream decode.

Runs inside the vllm-node image (see vllm_check.sh), one model per process:
    python3 lessons/18-llm-compressor/vllm_check.py <name> <model path or HF id>
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

from vllm import LLM, SamplingParams

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / ("build/test" if os.environ.get("BI_TEST") else "results")

PROMPTS = [
    "What is the capital of Australia? Answer in one word.",
    "What is 17 * 23? Answer with the number only.",
    "In one sentence: what does a GPU tensor core do?",
]


def main(name: str, model: str):
    llm = LLM(model=model, gpu_memory_utilization=0.40, max_model_len=4096, seed=0)
    greedy = SamplingParams(temperature=0.0, max_tokens=48)
    msgs = [[{"role": "user", "content": p}] for p in PROMPTS]
    outs = llm.chat(msgs, greedy, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    answers = [o.outputs[0].text.strip().replace("\n", " ") for o in outs]

    # single stream: one prompt, 512 new tokens, no early stop. Run twice, keep the second (warm).
    n = 512
    sp = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
    rates = []
    for _ in range(2):
        t = time.perf_counter()
        llm.generate(["The history of the transistor begins"], sp, use_tqdm=False)
        rates.append(n / (time.perf_counter() - t))
    row = {"name": name, "model": model, "decode tok/s (1 stream)": round(rates[-1], 1), "answers": answers}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"vllm_{name}.json").write_text(json.dumps(row, indent=2))
    print("RESULT", json.dumps(row))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
