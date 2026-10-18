"""Lesson 23 · Step 1: is our engine the same model? Compare with Hugging Face transformers.

    uv run -q --with safetensors --with transformers lessons/23-inference-from-scratch/check.py

Runs our engine first, keeps its logits on the CPU, frees it, then loads the reference (only one 16 GB copy
of the weights in memory at a time). Writes results/check.md/json.
"""
import gc
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402
from engine import DEV, Qwen3, generate, snapshot  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "In one sentence, what does a GPU tensor core do?",
]
N_GEN = 32


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = Qwen3.load()
    tok = AutoTokenizer.from_pretrained(m.snapshot)
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in PROMPTS]

    ours, gens = [], {}
    for x in ids:
        ours.append(m.forward(torch.tensor([x], device=DEV))[0].cpu())        # [T, V] no cache
    gens["cache"] = [generate(m, x, N_GEN, "cache") for x in ids]
    # Teacher forcing: feed the SAME tokens (prompt + our greedy continuation) to all three decode modes and
    # compare the logits of every step with one plain forward over the whole sequence.
    tf = []
    for x, g_ in zip(ids, gens["cache"]):
        seq = torch.tensor([x + g_], device=DEV)
        full = m.forward(seq)[0, len(x) - 1:-1]                                  # what each step should predict
        per_mode = {}
        for mode in ("nocache", "cache", "graph"):
            outs = []
            if mode == "nocache":
                outs = [m.forward(seq[:, :p + 1], last_only=True)[0, -1] for p in range(len(x) - 1, seq.shape[1] - 1)]
            else:
                c = m.new_cache(seq.shape[1])
                outs.append(m.forward(seq[:, :len(x)], c, 0, last_only=True)[0, -1])
                step = m.graph_step(c, seq.shape[1]) if mode == "graph" else None
                for p in range(len(x), seq.shape[1] - 1):
                    t = seq[0, p:p + 1]
                    outs.append((step(t, p) if step else m.forward(t.view(1, 1), c, p)).view(-1).clone())
            o = torch.stack(outs)
            per_mode[mode] = ((o - full).abs().max().item(), (o.argmax(-1) == full.argmax(-1)).float().mean().item())
        tf.append(per_mode)
    c = None
    del m
    gc.collect()
    torch.cuda.empty_cache()

    ref = AutoModelForCausalLM.from_pretrained(snapshot("Qwen/Qwen3-8B"), dtype=torch.bfloat16).to(DEV).eval()
    rows = []
    for p, x, o, g_cache in zip(PROMPTS, ids, ours, gens["cache"]):
        with torch.inference_mode():
            r = ref(torch.tensor([x], device=DEV)).logits[0].float().cpu()
            rg = ref.generate(torch.tensor([x], device=DEV), max_new_tokens=N_GEN, do_sample=False,
                              attention_mask=torch.ones(1, len(x), dtype=torch.long, device=DEV))[0, len(x):].tolist()
        lp_r, lp_o = torch.log_softmax(r, -1), torch.log_softmax(o, -1)
        kl = (lp_r.exp() * (lp_r - lp_o)).sum(-1)
        same = sum(a == b for a, b in zip(rg, g_cache))
        rows.append({"prompt": p.replace("\n", "\\n")[:40], "tokens": len(x),
                     "max |logit diff|": (r - o).abs().max().item(),
                     "mean |logit diff|": (r - o).abs().mean().item(),
                     "top-1 agree": f"{(r.argmax(-1) == o.argmax(-1)).float().mean().item() * 100:.0f}%",
                     "KL max (nats)": f"{kl.max().item():.2e}",
                     f"greedy {N_GEN} tokens identical to HF": f"{same}/{N_GEN}"})
        print(rows[-1], flush=True)
    for mode in ("nocache", "cache", "graph"):
        rows.append({"prompt": f"decode mode: {mode} (teacher-forced, {N_GEN} steps x {len(ids)} prompts)", "tokens": "",
                     "max |logit diff|": max(t[mode][0] for t in tf), "mean |logit diff|": None,
                     "top-1 agree": f"{100 * sum(t[mode][1] for t in tf) / len(tf):.0f}%", "KL max (nats)": "",
                     f"greedy {N_GEN} tokens identical to HF": "vs one full forward"})
    save_table(rows, HERE / "results" / "check", "Our engine vs Hugging Face transformers (BF16, Qwen3-8B)", floatfmt=".3f")
    print("first prompt, our greedy text:", repr(tok.decode(gens["cache"][0])))


if __name__ == "__main__":
    main()
