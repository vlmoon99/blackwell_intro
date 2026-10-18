"""Lesson 23 · Step 2: time our engine, and look at sampling.

    uv run -q --with safetensors --with transformers lessons/23-inference-from-scratch/run.py          # ~5 min
    uv run -q --with safetensors --with transformers lessons/23-inference-from-scratch/run.py --quick  # smoke test

Needs an idle GPU for the timings (other GPU programs distort them 2-3x).
Writes results/decode.*, prefill.*, sampling.*, samples.md and decode.png.
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table, time_cuda  # noqa: E402
from engine import DEV, Qwen3, generate  # noqa: E402
import sampling as S  # noqa: E402

RES = HERE / "results"
QUICK = "--quick" in sys.argv
BW = 245e9                 # measured read bandwidth, lesson 16
PEAK_BF16 = 87.1           # best BF16 matmul TFLOPS measured in lesson 02
CONTEXTS = [128] if QUICK else [128, 512, 1024, 2048, 4096]
PREFILLS = [128] if QUICK else [128, 512, 1024, 2048, 4096]
ITERS = 3 if QUICK else 20


def kv_bytes_per_token(cfg):
    """K and V, every layer, every KV head: 2 x 36 x 8 x 128 x 2 bytes = 144 KiB for Qwen3-8B in BF16."""
    return 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"] * 2


def decode_rows(m):
    cfg, rows, wb = m.cfg, [], m.weight_bytes_per_token()
    kvb = kv_bytes_per_token(cfg)
    g = torch.Generator(device=DEV).manual_seed(0)
    for ctx in CONTEXTS:
        ids = torch.randint(1000, 150000, (1, ctx + 1), device=DEV, generator=g)
        c = m.new_cache(ctx + 64)
        m.forward(ids[:, :ctx], c, 0, last_only=True)                     # prefill ctx tokens
        tok = ids[:, ctx:ctx + 1]
        bound_ms = (wb + kvb * (ctx + 1)) / BW * 1e3
        t_nc = time_cuda(lambda: m.forward(ids, last_only=True), warmup=1, iters=max(2, ITERS // 4))
        t_ca = time_cuda(lambda: m.forward(tok, c, ctx), warmup=3, iters=ITERS)
        step = m.graph_step(c, ctx + 64)
        t_gr = time_cuda(lambda: step(tok, ctx), warmup=3, iters=ITERS)
        for mode, t in (("no cache (recompute all)", t_nc), ("KV cache", t_ca), ("KV cache + CUDA graph", t_gr)):
            rows.append({"context": ctx, "mode": mode, "ms / token": t * 1e3, "tok/s": 1 / t,
                         "bound ms (bytes / 245 GB/s)": bound_ms, "% of bound": 100 * bound_ms / (t * 1e3),
                         "KV cache read MB": kvb * (ctx + 1) / 1e6})
            print(rows[-1], flush=True)
        del c, step
        torch.cuda.empty_cache()
    # a graph for a big bucket reads every slot of it: the cost of fixed shapes (lesson 24's paged attention fixes it)
    ctx, bucket = CONTEXTS[0], 4096
    ids = torch.randint(1000, 150000, (1, ctx + 1), device=DEV, generator=g)
    c = m.new_cache(bucket)
    m.forward(ids[:, :ctx], c, 0, last_only=True)
    step = m.graph_step(c, bucket)
    t = time_cuda(lambda: step(ids[:, ctx:], ctx), warmup=3, iters=ITERS)
    bound_ms = (wb + kvb * (ctx + 1)) / BW * 1e3
    rows.append({"context": ctx, "mode": f"KV cache + CUDA graph, {bucket}-slot bucket", "ms / token": t * 1e3,
                 "tok/s": 1 / t, "bound ms (bytes / 245 GB/s)": bound_ms, "% of bound": 100 * bound_ms / (t * 1e3),
                 "KV cache read MB": kvb * bucket / 1e6})
    print(rows[-1], flush=True)
    return rows


def prefill_rows(m):
    cfg = m.cfg
    n_block = sum(t.numel() for l in m.layers for t in l.values() if t.dim() == 2)   # matmul weights of the blocks
    rows = []
    for T in PREFILLS:
        ids = torch.randint(1000, 150000, (1, T), device=DEV)
        c = m.new_cache(T)
        t = time_cuda(lambda: m.forward(ids, c, 0, last_only=True), warmup=1, iters=max(2, ITERS // 4))
        attn = cfg["num_hidden_layers"] * 2 * cfg["num_attention_heads"] * cfg["head_dim"] * T * T   # QK^T + PV, causal half
        flops = 2 * n_block * T + attn + 2 * m.lm_head.numel()
        rows.append({"prompt tokens": T, "ms": t * 1e3, "tokens/s": T / t, "TFLOPS": flops / t / 1e12,
                     "% of BF16 matmul peak (lesson 02)": 100 * flops / t / 1e12 / PEAK_BF16,
                     "attention share of FLOPs": attn / flops})
        print(rows[-1], flush=True)
        del c
    return rows


def sampling_rows(m, tok):
    prompts = {"confident": "The capital of France is", "open": "Once upon a time, there was a"}
    settings = [("greedy", dict(t=0)), ("temperature 0.7", dict(t=0.7)), ("temperature 1.0", dict(t=1.0)),
                ("temperature 1.5", dict(t=1.5)), ("top-k 50", dict(t=1.0, k=50)), ("top-p 0.9", dict(t=1.0, p=0.9)),
                ("min-p 0.1", dict(t=1.0, minp=0.1))]
    rows, texts = [], ["### Samples (24 tokens, seed 0)\n"]
    for pname, p in prompts.items():
        ids = tok(p, add_special_tokens=False)["input_ids"]
        logits = m.forward(torch.tensor([ids], device=DEV), last_only=True)[0, -1]
        for sname, kw in settings:
            l = logits.clone()
            if kw["t"] == 0:
                l = S.allow_only(l, [int(l.argmax())])
            else:
                l = S.temperature(l, kw["t"])
                l = S.top_k(l, kw["k"]) if "k" in kw else l
                l = S.top_p(l, kw["p"]) if "p" in kw else l
                l = S.min_p(l, kw["minp"]) if "minp" in kw else l
            ent, n = S.stats(l)
            top = l.softmax(-1).topk(3)
            rows.append({"prompt": pname, "setting": sname, "entropy (nats)": ent, "tokens that can be picked": n,
                         "top 3": ", ".join(f"{tok.decode([int(i)])!r} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))})
        if pname == "open":
            for sname, kw in settings + [("temperature 1.0 + repetition penalty 1.3", dict(t=1.0, rep=1.3))]:
                out = generate(m, ids, 24, "cache", sampler=S.make_sampler(**kw))
                texts.append(f"- **{sname}**: {p}**{tok.decode(out)!r}**")
    # constrained decoding: only " Yes" or " No" may follow
    q = "Question: Is Paris the capital of Germany? Answer (Yes or No):"
    ids = tok(q, add_special_tokens=False)["input_ids"]
    logits = m.forward(torch.tensor([ids], device=DEV), last_only=True)[0, -1]
    yes, no = tok.encode(" Yes", add_special_tokens=False)[0], tok.encode(" No", add_special_tokens=False)[0]
    free = logits.softmax(-1)
    con = S.allow_only(logits, [yes, no]).softmax(-1)
    texts.append(f"\n### Constrained decoding\n\n`{q}`\n\n- free: top token {tok.decode([int(free.argmax())])!r}, "
                 f"P(' Yes') = {free[yes]:.3f}, P(' No') = {free[no]:.3f}, the other {len(free) - 2:,} tokens share "
                 f"{1 - free[yes] - free[no]:.3f}\n- allow only ' Yes' / ' No': P(' Yes') = {con[yes]:.3f}, P(' No') = {con[no]:.3f}")
    return rows, "\n".join(texts) + "\n"


def plot(rows):
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode, style in (("no cache (recompute all)", "o-"), ("KV cache", "s-"), ("KV cache + CUDA graph", "^-")):
        pts = [(r["context"], r["ms / token"]) for r in rows if r["mode"] == mode]
        ax.plot(*zip(*pts), style, label=mode)
    pts = sorted({(r["context"], r["bound ms (bytes / 245 GB/s)"]) for r in rows if "bucket" not in r["mode"]})
    ax.plot(*zip(*pts), "k--", label="bound: (weights + KV cache) / 245 GB/s")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("context length (tokens already in the conversation)")
    ax.set_ylabel("ms per generated token")
    ax.set_title("Qwen3-8B BF16 decode, our engine on GB10")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RES / "decode.png", dpi=120)


def main():
    from transformers import AutoTokenizer
    m = Qwen3.load()
    tok = AutoTokenizer.from_pretrained(m.snapshot)
    RES.mkdir(exist_ok=True)
    sfx = "_quick" if QUICK else ""
    print(f"weights read per token: {m.weight_bytes_per_token() / 1e9:.2f} GB, KV cache per token: "
          f"{kv_bytes_per_token(m.cfg) / 1024:.0f} KiB", flush=True)
    d = decode_rows(m)
    save_table(d, RES / f"decode{sfx}", "Decode: one new token, batch 1, BF16", floatfmt=".1f")
    save_table(prefill_rows(m), RES / f"prefill{sfx}", "Prefill: the whole prompt in one forward pass", floatfmt=".2f")
    rows, text = sampling_rows(m, tok)
    save_table(rows, RES / f"sampling{sfx}", "Next-token distribution after each sampling rule", floatfmt=".2f")
    (RES / f"samples{sfx}.md").write_text(text)
    print(text)
    if not QUICK:
        plot(d)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
