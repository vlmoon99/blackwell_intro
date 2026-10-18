"""Lesson 21: the lesson 19 worker, for exllamav3 instead of vLLM (runs INSIDE the bi-exl3 container).

Writes the same files as lessons/19-eval-harness/worker.py, so eval.py compares EXL3 like any other model:
  models/eval_cache/<name>/topk.npz     top-K logprobs on the shared wikitext token set
  models/eval_cache/<name>/worker.json  GSM8K, MMLU, speed, timings
Same data, prompts, greedy decoding and token counts as the vLLM worker; only the engine differs.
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
import torch
from transformers import AutoTokenizer

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.generator.sampler import ArgmaxSampler

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / "models" / "eval_cache"
DATA = CACHE / "data"
FWD = {"attn_mode": "flash_attn_nc"}   # cache-free forward (exllamav3 falls back to its own kernels without flash-attn)


def chat(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


@torch.inference_mode()
def logits_of(model, ids: torch.Tensor) -> torch.Tensor:
    return model.forward(ids, dict(FWD)).float()


def run_jobs(gen, prompts: list[list[int]], max_new: int, stop: list[int] | None):
    """Enqueue all prompts at once (the generator batches them), return (token ids per prompt, eos reasons)."""
    out, reason = {}, {}
    for i, p in enumerate(prompts):
        gen.enqueue(Job(input_ids=torch.tensor([p]), max_new_tokens=max_new, sampler=ArgmaxSampler(),
                        stop_conditions=stop or [], identifier=i))
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if r.get("stage") != "streaming":
                continue
            i = r["identifier"]
            t = r.get("token_ids")
            if t is not None:
                out.setdefault(i, []).extend(t.flatten().tolist())
            if r.get("eos"):
                reason[i] = r.get("eos_reason")
    return [out.get(i, []) for i in range(len(prompts))], [reason.get(i) for i in range(len(prompts))]


def run_logprobs(model, args, out, odir):
    seqs = json.loads((CACHE / f"tokens_{args.n_seq}x{args.seq_len}.json").read_text())  # built by the BF16 run
    K, L = args.k, args.seq_len - 1
    ids = np.zeros((len(seqs), L, K), np.int32)
    lps = np.zeros((len(seqs), L, K), np.float32)
    actual = np.zeros((len(seqs), L), np.float32)
    t0 = time.time()
    for i, s in enumerate(seqs):
        x = torch.tensor([s])
        lp = torch.log_softmax(logits_of(model, x)[0, :-1], -1)          # position j predicts token j+1
        top = lp.topk(K, -1)
        ids[i], lps[i] = top.indices.cpu().numpy(), top.values.cpu().numpy()
        actual[i] = lp.gather(-1, x[0, 1:].to(lp.device)[:, None])[:, 0].cpu().numpy()
    np.savez(odir / "topk.npz", ids=ids, lps=lps, actual=actual)
    out["logprobs"] = {"n_seq": len(seqs), "seq_len": args.seq_len, "k": K, "positions": int(len(seqs) * L),
                       "seconds_total": round(time.time() - t0, 1)}


def gsm8k_extract(text):
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    s = m.group(1) if m else (re.findall(r"-?[\d,]*\.?\d+", text) or [None])[-1]
    try:
        return float(s.replace(",", "")) if s else None
    except ValueError:
        return None


def run_gsm8k(gen, tok, args, out):
    qs = json.loads((DATA / "gsm8k_test.json").read_text())[: args.gsm8k_n]
    prompts = [tok(chat(tok, q["question"] + "\n\nSolve it step by step. On the last line write the final answer as '#### <number>'."),
                   add_special_tokens=False)["input_ids"] for q in qs]
    t0 = time.time()
    outs, reasons = run_jobs(gen, prompts, 1024, [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")])
    secs = time.time() - t0
    correct = []
    for q, o in zip(qs, outs):
        gold = float(q["answer"].split("####")[-1].strip().replace(",", ""))
        p = gsm8k_extract(tok.decode(o, skip_special_tokens=True))
        correct.append(int(p is not None and abs(p - gold) < 1e-6))
    out["gsm8k"] = {"n": len(qs), "correct": correct, "accuracy": float(np.mean(correct)), "seconds": round(secs, 1),
                    "generated_tokens": int(sum(len(o) for o in outs)),
                    "truncated": int(sum(r == "max_new_tokens" for r in reasons))}


def run_mmlu(model, tok, args, out):
    qs = json.loads((DATA / "mmlu_test.json").read_text())
    letters = "ABCD"
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
    t0, correct, no_letter = time.time(), [], 0
    for q in qs:
        body = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(q["choices"]))
        p = chat(tok, f"The following is a multiple choice question about {q['subject'].replace('_', ' ')}.\n\n"
                      f"{q['question']}\n{body}\n\nAnswer with the letter only.")
        lp = torch.log_softmax(logits_of(model, torch.tensor([tok(p, add_special_tokens=False)["input_ids"]]))[0, -1], -1)
        top = set(lp.topk(args.k).indices.tolist())          # same rule as the vLLM worker: letter must be in top-k
        scores = [lp[t].item() if t in top else -np.inf for t in letter_ids]
        if all(s == -np.inf for s in scores):
            no_letter += 1
            correct.append(0)
            continue
        correct.append(int(int(np.argmax(scores)) == q["answer"]))
    out["mmlu"] = {"n": len(qs), "correct": correct, "accuracy": float(np.mean(correct)),
                   "seconds": round(time.time() - t0, 1), "no_letter_in_topk": no_letter, "k": args.k}


def run_speed(gen, tok, args, out):
    rng = np.random.default_rng(0)

    def timed(n, max_new):
        p = [rng.integers(1000, 150000, args.prompt_len).tolist() for _ in range(n)]
        t0 = time.perf_counter()
        run_jobs(gen, p, max_new, None)      # no stop tokens: exactly max_new tokens, like ignore_eos
        return time.perf_counter() - t0

    t_start = time.time()
    timed(4, 32)
    ttft = statistics.median(timed(1, 1) for _ in range(7))
    gen_len = args.gen_len
    single = statistics.median(timed(1, gen_len) for _ in range(3))
    res = {"prompt_len": args.prompt_len, "gen_len": gen_len, "ttft_ms": round(ttft * 1e3, 1),
           "decode_tok_s_single": round((gen_len - 1) / (single - ttft), 1), "e2e_tok_s_single": round(gen_len / single, 1)}
    for c in (8, 32):
        res[f"throughput_tok_s_c{c}"] = round(c * gen_len / statistics.median(timed(c, gen_len) for _ in range(2)), 1)
    res["seconds"] = round(time.time() - t_start, 1)
    out["speed"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--metrics", default="logprobs,gsm8k,mmlu,speed")
    ap.add_argument("--vllm", default="{}")              # accepted for compatibility with eval.py, unused
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--gsm8k-n", type=int, default=500)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--gen-len", type=int, default=256)
    args = ap.parse_args()

    odir = CACHE / args.name
    odir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=64 * 1024)
    model.load()
    load_s = time.time() - t0
    gen = Generator(model=model, cache=cache, tokenizer=Tokenizer.from_config(config))
    tok = AutoTokenizer.from_pretrained(args.model)
    # eval.py reads this line (vLLM prints the same) for the bandwidth bound: weights only, not the KV cache
    wgib = sum(f.stat().st_size for f in pathlib.Path(args.model).glob("*.safetensors")) / 2**30
    print(f"Model loading took {wgib:.4f} GiB (checkpoint tensors)", flush=True)

    prev = odir / "worker.json"
    out = json.loads(prev.read_text()) if prev.exists() else {}
    import importlib.metadata as md
    out.update({"name": args.name, "model": args.model, "engine": "exllamav3", "load_seconds": round(load_s, 1),
                "versions": {"exllamav3": md.version("exllamav3"), "torch": torch.__version__}})
    for m in args.metrics.split(","):
        t = time.time()
        print(f"[worker] {args.name}: {m} ...", flush=True)
        {"logprobs": lambda: run_logprobs(model, args, out, odir),
         "gsm8k": lambda: run_gsm8k(gen, tok, args, out),
         "mmlu": lambda: run_mmlu(model, tok, args, out),
         "speed": lambda: run_speed(gen, tok, args, out)}[m]()
        print(f"[worker] {args.name}: {m} done in {time.time() - t:.0f}s", flush=True)
        (odir / "worker.json").write_text(json.dumps(out))
    os._exit(0)


if __name__ == "__main__":
    main()
