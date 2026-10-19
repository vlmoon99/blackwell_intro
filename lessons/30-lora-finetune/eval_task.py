"""Lesson 30 · Step 3: task accuracy before and after, served by vLLM (runs INSIDE the vllm-node container).

    python3 lessons/30-lora-finetune/eval_task.py --model Qwen/Qwen3-8B --adapter models/lora-banking77-Qwen3-8B

One engine, the base model with LoRA enabled: every test message is answered twice, once by the plain base
model and once through the adapter (vLLM applies LoRA per request). Same prompt, greedy, thinking off.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "models" / "banking77"
sys.path.insert(0, str(HERE))
from prompt import build_prompt  # noqa: E402


def score(outs, data, labels):
    lab = set(labels)
    preds = [o.outputs[0].text.strip().strip("`'\". ") for o in outs]
    correct = [int(p == ex["label"]) for p, ex in zip(preds, data)]
    valid = [int(p in lab) for p in preds]
    wrong = collections.Counter((ex["label"], p) for p, ex, c in zip(preds, data, correct) if not c)
    return {"n": len(data), "accuracy": sum(correct) / len(data), "valid label": sum(valid) / len(data),
            "mean answer chars": sum(len(p) for p in preds) / len(preds), "correct": correct,
            "examples": [{"text": ex["text"], "gold": ex["label"], "answer": p[:200]} for p, ex in list(zip(preds, data))[:8]],
            "top confusions": [[g, p[:60], n] for (g, p), n in wrong.most_common(10)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n", type=int, default=0, help="test messages (0 = all 3,076)")
    ap.add_argument("--out", default=str(HERE / "results" / "task_eval.json"))
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    args = ap.parse_args()
    labels = json.loads((DATA / "labels.json").read_text())
    test = json.loads((DATA / "test.json").read_text())
    test = test[: args.n] if args.n else test

    llm = LLM(model=args.model, enable_lora=True, max_lora_rank=16, max_model_len=2048,
              gpu_memory_utilization=args.gpu_mem, seed=0)
    tok = llm.get_tokenizer()
    prompts = [build_prompt(tok, labels, ex["text"]) for ex in test]
    sp = SamplingParams(temperature=0.0, max_tokens=48)
    res = {}
    for name, lora in (("base", None), ("lora", LoRARequest("banking77", 1, str(ROOT / args.adapter)))):
        t0 = time.time()
        outs = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
        res[name] = score(outs, test, labels)
        res[name]["seconds"] = round(time.time() - t0, 1)
        print(name, {k: v for k, v in res[name].items() if k in ("accuracy", "valid label", "mean answer chars", "seconds")},
              flush=True)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
