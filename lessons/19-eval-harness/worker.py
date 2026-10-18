"""Lesson 19 · Step 2 (runs INSIDE the vLLM container): load one model once, measure it.

Started by eval.py, one container per model. Writes:
  models/eval_cache/<name>/topk.npz   top-K logprobs at every position of the fixed token set (big, not in git)
  models/eval_cache/<name>/worker.json  everything else (task answers, speed, timings)

Metrics (choose with --metrics):
  logprobs  prompt_logprobs (top-K) on fixed wikitext-2 sequences  -> KL vs BF16, perplexity (computed by eval.py)
  gsm8k     greedy chat answers, number after '####'
  mmlu      0-shot, letter with the highest next-token logprob among A/B/C/D
  speed     time to first token, single-stream decode tok/s, throughput at concurrency 8 and 32
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import statistics
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / "models" / "eval_cache"
DATA = CACHE / "data"


def build_token_set(tok, n_seq: int, seq_len: int) -> list[list[int]]:
    """Concatenate wikitext-2 test, tokenize once, cut into n_seq chunks of seq_len tokens.
    Built from the first model's tokenizer and saved, so every model sees the exact same ids."""
    f = CACHE / f"tokens_{n_seq}x{seq_len}.json"
    if f.exists():
        return json.loads(f.read_text())
    text = "".join(json.loads((DATA / "wikitext2_test.json").read_text()))
    ids = tok(text, add_special_tokens=False)["input_ids"]
    seqs = [ids[i * seq_len:(i + 1) * seq_len] for i in range(n_seq)]
    assert len(seqs[-1]) == seq_len, f"not enough text: {len(ids)} tokens"
    f.write_text(json.dumps(seqs))
    return seqs


def chat(tok, user: str) -> str:
    # Qwen3 is a hybrid "thinking" model; enable_thinking=False gives direct answers (and an empty <think></think>).
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def run_logprobs(llm, tok, args, out: dict, odir: pathlib.Path):
    from vllm import SamplingParams, TokensPrompt
    seqs = build_token_set(tok, args.n_seq, args.seq_len)
    K = args.k
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=K, detokenize=False)
    t0 = time.time()
    res = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs], sp, use_tqdm=False)
    t_model = time.time() - t0
    L = args.seq_len - 1  # position 0 has no prediction
    ids = np.zeros((len(seqs), L, K), np.int32)
    lps = np.full((len(seqs), L, K), -np.inf, np.float32)
    actual = np.zeros((len(seqs), L), np.float32)
    for i, r in enumerate(res):
        pl = r.prompt_logprobs
        for j in range(1, args.seq_len):
            d = pl[j]
            target = seqs[i][j]
            actual[i, j - 1] = d[target].logprob
            top = sorted(((v.rank, t, v.logprob) for t, v in d.items() if v.rank is not None and v.rank <= K))
            for k, (_, t, lp) in enumerate(top[:K]):
                ids[i, j - 1, k] = t
                lps[i, j - 1, k] = lp
    np.savez(odir / "topk.npz", ids=ids, lps=lps, actual=actual)
    out["logprobs"] = {"n_seq": len(seqs), "seq_len": args.seq_len, "k": K, "positions": int(len(seqs) * L),
                       "seconds_model": round(t_model, 1), "seconds_total": round(time.time() - t0, 1)}


def gsm8k_extract(text: str):
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:  # fall back to the last number in the answer
        nums = re.findall(r"-?[\d,]*\.?\d+", text)
        if not nums:
            return None
        s = nums[-1]
    else:
        s = m.group(1)
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def run_gsm8k(llm, tok, args, out: dict):
    from vllm import SamplingParams
    qs = json.loads((DATA / "gsm8k_test.json").read_text())[: args.gsm8k_n]
    prompts = [chat(tok, q["question"] + "\n\nSolve it step by step. On the last line write the final answer as '#### <number>'.")
               for q in qs]
    sp = SamplingParams(temperature=0.0, max_tokens=1024)
    t0 = time.time()
    res = llm.generate(prompts, sp, use_tqdm=False)
    secs = time.time() - t0
    correct, preds, gen_tokens, truncated = [], [], 0, 0
    for q, r in zip(qs, res):
        gold = float(q["answer"].split("####")[-1].strip().replace(",", ""))
        o = r.outputs[0]
        p = gsm8k_extract(o.text)
        preds.append(p)
        correct.append(int(p is not None and abs(p - gold) < 1e-6))
        gen_tokens += len(o.token_ids)
        truncated += int(o.finish_reason == "length")
    out["gsm8k"] = {"n": len(qs), "correct": correct, "accuracy": float(np.mean(correct)), "seconds": round(secs, 1),
                    "generated_tokens": gen_tokens, "truncated": truncated}


def run_mmlu(llm, tok, args, out: dict):
    from vllm import SamplingParams
    qs = json.loads((DATA / "mmlu_test.json").read_text())
    letters = "ABCD"
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
    prompts = []
    for q in qs:
        subject = q["subject"].replace("_", " ")
        body = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(q["choices"]))
        prompts.append(chat(tok, f"The following is a multiple choice question about {subject}.\n\n"
                                 f"{q['question']}\n{body}\n\nAnswer with the letter only."))
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=args.k, detokenize=False)
    t0 = time.time()
    res = llm.generate(prompts, sp, use_tqdm=False)
    secs = time.time() - t0
    correct, no_letter = [], 0
    for q, r in zip(qs, res):
        lp = r.outputs[0].logprobs[0]
        scores = [lp[t].logprob if t in lp else -np.inf for t in letter_ids]
        if all(s == -np.inf for s in scores):  # no letter among the top-k: count as wrong (argmax would pick "A")
            no_letter += 1
            correct.append(0)
            continue
        correct.append(int(int(np.argmax(scores)) == q["answer"]))
    out["mmlu"] = {"n": len(qs), "correct": correct, "accuracy": float(np.mean(correct)), "seconds": round(secs, 1),
                   "no_letter_in_topk": no_letter, "k": args.k}


def run_speed(llm, tok, args, out: dict):
    from vllm import SamplingParams, TokensPrompt
    rng = np.random.default_rng(0)
    vocab = min(len(tok), 150000)

    def prompts(n):
        return [TokensPrompt(prompt_token_ids=rng.integers(1000, vocab, args.prompt_len).tolist()) for _ in range(n)]

    def timed(n, max_tokens):
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True, detokenize=False)
        p = prompts(n)
        t0 = time.perf_counter()
        llm.generate(p, sp, use_tqdm=False)
        return time.perf_counter() - t0

    t_start = time.time()
    timed(4, 32)  # warm-up
    ttft = statistics.median(timed(1, 1) for _ in range(7))
    gen = args.gen_len
    single = statistics.median(timed(1, gen) for _ in range(3))
    res = {"prompt_len": args.prompt_len, "gen_len": gen, "ttft_ms": round(ttft * 1e3, 1),
           "decode_tok_s_single": round((gen - 1) / (single - ttft), 1), "e2e_tok_s_single": round(gen / single, 1)}
    for c in (8, 32):
        t = statistics.median(timed(c, gen) for _ in range(2))
        res[f"throughput_tok_s_c{c}"] = round(c * gen / t, 1)
    res["seconds"] = round(time.time() - t_start, 1)
    out["speed"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--metrics", default="logprobs,gsm8k,mmlu,speed")
    ap.add_argument("--vllm", default="{}", help="extra LLM(...) kwargs as JSON")
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--gsm8k-n", type=int, default=500)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--gen-len", type=int, default=256)
    args = ap.parse_args()

    from vllm import LLM
    odir = CACHE / args.name
    odir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(model=args.model, gpu_memory_utilization=args.gpu_mem, max_model_len=4096,
                  max_logprobs=max(args.k, 20), enable_prefix_caching=False, seed=0)
    kwargs.update(json.loads(args.vllm))
    t0 = time.time()
    llm = LLM(**kwargs)
    tok = llm.get_tokenizer()
    prev = odir / "worker.json"
    out = json.loads(prev.read_text()) if prev.exists() else {}  # keep metrics from earlier runs
    out.update({"name": args.name, "model": args.model, "vllm_kwargs": kwargs, "load_seconds": round(time.time() - t0, 1)})
    import vllm, torch
    out["versions"] = {"vllm": vllm.__version__, "torch": torch.__version__}
    for m in args.metrics.split(","):
        print(f"[worker] {args.name}: {m} ...", flush=True)
        t = time.time()
        {"logprobs": lambda: run_logprobs(llm, tok, args, out, odir),
         "gsm8k": lambda: run_gsm8k(llm, tok, args, out),
         "mmlu": lambda: run_mmlu(llm, tok, args, out),
         "speed": lambda: run_speed(llm, tok, args, out)}[m]()
        print(f"[worker] {args.name}: {m} done in {time.time() - t:.0f}s", flush=True)
        (odir / "worker.json").write_text(json.dumps(out))  # save after each metric (resumable)
    os._exit(0)  # skip slow engine teardown


if __name__ == "__main__":
    main()
