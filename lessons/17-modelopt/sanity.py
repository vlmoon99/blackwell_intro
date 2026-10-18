"""Lesson 17: load a checkpoint in vLLM, answer 3 fixed prompts, and time one decode stream.

Runs inside the vLLM container (see quantize.sh):
    python3 sanity.py --model models/Qwen3-8B-NVFP4-modelopt --name NVFP4 --out results/sanity_NVFP4.json
Lesson 19 does the proper evaluation; this only checks that the checkpoint loads, talks, and how fast it decodes.
"""
import argparse
import json
import pathlib
import time

from vllm import LLM, SamplingParams

PROMPTS = [
    "In two sentences, why does a smaller number format make LLM inference faster?",
    "A train leaves at 14:10 and arrives at 16:45. How many minutes is the trip? Answer with the number and one line of working.",
    "Write a Python one-liner that returns the squares of the even numbers in a list xs.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    try:
        llm = LLM(model=args.model, gpu_memory_utilization=0.45, max_model_len=4096, seed=0)
    except Exception as e:  # e.g. a quant format this vLLM version can't load: record it, don't crash
        msg = str(e).splitlines()
        err = next((l.strip() for l in msg if "support" in l), msg[0] if msg else repr(e))
        pathlib.Path(args.out).write_text(json.dumps({"name": args.name, "model": args.model, "error": err}, indent=2))
        print("vLLM could not load", args.model, ":", err)
        return
    load_s = time.time() - t0

    chats = [[{"role": "user", "content": p}] for p in PROMPTS]
    greedy = SamplingParams(temperature=0, max_tokens=160)
    outs = llm.chat(chats, greedy, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    answers = [o.outputs[0].text.strip() for o in outs]

    # Decode speed: one stream, 256 new tokens, ignore EOS so every run makes exactly 256.
    speed = SamplingParams(temperature=0, max_tokens=256, ignore_eos=True)
    llm.generate(["Warm-up."], SamplingParams(max_tokens=16), use_tqdm=False)
    runs = []
    for _ in range(3):
        t0 = time.time()
        o = llm.generate(["Tell me about the history of computing."], speed, use_tqdm=False)[0]
        runs.append(len(o.outputs[0].token_ids) / (time.time() - t0))
    res = {"name": args.name, "model": args.model, "load_s": round(load_s, 1),
           "decode_tok_s": round(sorted(runs)[1], 1), "answers": dict(zip(PROMPTS, answers))}
    pathlib.Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
