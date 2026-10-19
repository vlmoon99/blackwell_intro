"""Lesson 30 · Check: did the fine-tune make the model better at MMLU, or better at our MMLU *metric*?

The harness (lesson 19) scores MMLU from the FIRST generated token only: the letter A/B/C/D with the highest
logprob. The fine-tune trained "answer with the label only". So this compares, for base and merged model:
  - how much probability the first token puts on the four letters at all,
  - first-token accuracy (the harness metric),
  - generated accuracy: let the model write up to 32 tokens, then parse its letter.
Runs INSIDE the vllm-node container:
    python3 lessons/30-lora-finetune/mmlu_check.py base       # one model per process (vLLM memory)
    python3 lessons/30-lora-finetune/mmlu_check.py merged
"""
import json
import math
import pathlib
import re
import sys

from vllm import LLM, SamplingParams

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "models" / "eval_cache" / "data"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "mmlu_check.json"
MODELS = {"base": "/hf/hub/models--Qwen--Qwen3-8B", "merged": "models/qwen3-8b-banking77-merged"}


def snapshot(p):
    p = pathlib.Path(p)
    return str(next((p / "snapshots").glob("*"))) if (p / "snapshots").exists() else p.as_posix()


def parse_letter(text):
    m = re.search(r"\b([ABCD])\b", text.strip())
    return "ABCD".index(m.group(1)) if m else None


def main():
    qs = json.loads((DATA / "mmlu_test.json").read_text())
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in sys.argv[1:] or MODELS:
        path = MODELS[name]
        llm = LLM(model=snapshot(path), gpu_memory_utilization=0.40, max_model_len=4096, max_logprobs=100, seed=0)
        tok = llm.get_tokenizer()
        letters = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
        prompts = []
        for q in qs:   # exactly the harness prompt (lessons/19-eval-harness/worker.py)
            body = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(q["choices"]))
            user = (f"The following is a multiple choice question about {q['subject'].replace('_', ' ')}.\n\n"
                    f"{q['question']}\n{body}\n\nAnswer with the letter only.")
            prompts.append(tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False))
        first = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=1, logprobs=100), use_tqdm=False)
        gen = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
        mass, c_first, c_gen, unparsed, starts_letter, first_tok = [], [], [], 0, 0, {}
        for q, f, g in zip(qs, first, gen):
            lp = f.outputs[0].logprobs[0]
            sc = [lp[t].logprob if t in lp else -math.inf for t in letters]
            mass.append(sum(math.exp(s) for s in sc))
            c_first.append(int(max(range(4), key=lambda i: sc[i]) == q["answer"]))
            top = max(lp.items(), key=lambda kv: kv[1].logprob)[0]
            first_tok[tok.decode([top])] = first_tok.get(tok.decode([top]), 0) + 1
            text = g.outputs[0].text
            starts_letter += int(text.strip()[:1] in "ABCD" and text.strip() != "")
            p = parse_letter(text)
            unparsed += int(p is None)
            c_gen.append(int(p == q["answer"]))
        n = len(qs)
        res[name] = {"n": n, "letter mass on first token": sum(mass) / n,
                     "first-token accuracy (harness)": sum(c_first) / n, "generated accuracy": sum(c_gen) / n,
                     "answers starting with a letter": starts_letter / n, "unparsed": unparsed / n,
                     "most common first tokens": sorted(first_tok.items(), key=lambda kv: -kv[1])[:6],
                     "correct_first": c_first, "correct_gen": c_gen}
        print(name, {k: v for k, v in res[name].items() if not k.startswith("correct")}, flush=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
