"""Lesson 29: how much memory does fine-tuning take? Predict it from a formula, then measure it.

Runs inside the bi-ft image (Dockerfile: the GB10 vLLM image + peft, bitsandbytes), via run.sh:
    bash lessons/29-finetune-memory/run.sh               # all models and methods, ~25 min
    bash lessons/29-finetune-memory/run.sh --smoke       # Qwen3-0.6B only, 3 steps, nothing saved

Each configuration runs in its own Python process, so its peak memory is clean.
Methods:
  full        all weights trained, BF16 weights + BF16 grads + AdamW states (BF16, same dtype as the params)
  full-8bit   the same with bitsandbytes 8-bit AdamW (states in 8 bits)
  lora        frozen BF16 base, LoRA rank 16 on all 7 linears of every layer (FP32 adapter + FP32 AdamW)
  qlora       frozen 4-bit NF4 base (bitsandbytes), same LoRA
Every method runs with and without gradient checkpointing.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
sys.path.insert(0, str(ROOT))

MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"]
METHODS = ["full", "full-8bit", "lora", "qlora"]
SEQ, BATCH, RANK = 1024, 4, 16
STEPS_WARM, STEPS_TIMED = 3, 8
BUDGET_GB = 90           # skip configs predicted above this: the OS and other programs need the rest of the 128 GB
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def arch(model_id: str) -> dict:
    """Read the shapes we need from config.json in the HF cache."""
    hf = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface"))
    snap = next((hf / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots").glob("*"))
    c = json.loads((snap / "config.json").read_text())
    d, L, ff = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"]
    hd = c.get("head_dim", d // c["num_attention_heads"])
    q, kv = c["num_attention_heads"] * hd, c["num_key_value_heads"] * hd
    lin = {"q_proj": (d, q), "k_proj": (d, kv), "v_proj": (d, kv), "o_proj": (q, d),
           "gate_proj": (d, ff), "up_proj": (d, ff), "down_proj": (ff, d)}
    n_lin = L * sum(i * o for i, o in lin.values())
    n_emb = c["vocab_size"] * d * (1 if c.get("tie_word_embeddings") else 2)
    n_lora = L * RANK * sum(i + o for i, o in lin.values())
    return {"d": d, "L": L, "vocab": c["vocab_size"], "n_lin": n_lin, "n_emb": n_emb,
            "n_total": n_lin + n_emb + L * 4 * d, "n_lora": n_lora, "tied": c.get("tie_word_embeddings", False)}


def predict(model_id: str, method: str, ckpt: bool) -> dict:
    """Bytes = weights + grads + optimizer states + activations (+ logits). GB = 1e9 bytes."""
    a = arch(model_id)
    N, Nl = a["n_total"], a["n_lora"]
    if method == "full":
        w, g, opt = 2 * N, 2 * N, 4 * N                 # BF16 weights, BF16 grads, AdamW m+v in BF16
    elif method == "full-8bit":
        w, g, opt = 2 * N, 2 * N, 2 * N                 # m+v in 8 bits each
    elif method == "lora":
        w, g, opt = 2 * N + 4 * Nl, 4 * Nl, 8 * Nl      # frozen BF16 base + FP32 adapter, grads, AdamW
    else:  # qlora: NF4 linears (4 bits + one FP32 scale per 64 ≈ 4.5 bits), embeddings stay BF16
        w, g, opt = a["n_lin"] * 4.5 / 8 + 2 * (N - a["n_lin"]) + 4 * Nl, 4 * Nl, 8 * Nl
    tokens = SEQ * BATCH
    # activations kept for backward, per layer per token (BF16): ~34·d without checkpointing (Korthikanti et al.,
    # counting attention through a fused kernel, so no s² term), only the layer input 2·d with it
    act = a["L"] * tokens * a["d"] * (2 if ckpt else 34)
    logits = tokens * a["vocab"] * 14                    # measured: BF16 logits + FP32 copy + log-softmax + grads
    tot = w + g + opt + act + logits
    gb = lambda x: x / 1e9
    return {"params B": N / 1e9, "trainable M": (N if method.startswith("full") else Nl) / 1e6,
            "weights GB": gb(w), "grads GB": gb(g), "optimizer GB": gb(opt), "activations GB": gb(act),
            "logits GB": gb(logits), "predicted GB": gb(tot)}


def run_one(model_id: str, method: str, ckpt: bool, steps_warm: int, steps_timed: int) -> dict:
    import torch
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    kw = {"dtype": torch.bfloat16}
    if method == "qlora":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if method != "qlora":
        model.to("cuda")
    model.config.use_cache = False
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if method in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model
        if method == "qlora":
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=ckpt)
        if ckpt:
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, target_modules=TARGETS, lora_dropout=0.0))
        for p in model.parameters():                     # adapters in FP32 (the usual choice)
            if p.requires_grad:
                p.data = p.data.float()
    model.train()   # from_pretrained returns eval mode, and gradient checkpointing only works in train mode
    params = [p for p in model.parameters() if p.requires_grad]
    if method == "full-8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=1e-5)
    else:
        opt = torch.optim.AdamW(params, lr=1e-5 if method.startswith("full") else 1e-4)
    vocab = model.config.vocab_size
    x = torch.randint(0, vocab, (BATCH, SEQ), device="cuda")
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times, phase = [], {"forward": 0, "backward": 0, "optimizer": 0}

    def peak(name):                     # peak of the phase that just ended, then start a new one
        torch.cuda.synchronize()
        phase[name] = max(phase[name], torch.cuda.max_memory_allocated())
        torch.cuda.reset_peak_memory_stats()

    for i in range(steps_warm + steps_timed):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=method in ("lora", "qlora")):
            loss = model(input_ids=x, labels=x).loss
        peak("forward")
        loss.backward()
        peak("backward")
        opt.step()
        opt.zero_grad(set_to_none=True)
        peak("optimizer")
        if i >= steps_warm:
            times.append(time.perf_counter() - t)
    step = sorted(times)[len(times) // 2]
    return {"model": model_id, "method": method, "grad ckpt": ckpt,
            "measured GB": max(phase.values()) / 1e9, "after load GB": base / 1e9,
            **{f"peak {k} GB": v / 1e9 for k, v in phase.items()},
            "step s": step, "tokens/s": BATCH * SEQ / step, "loss": float(loss)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--one", nargs=3, metavar=("MODEL", "METHOD", "CKPT"))
    args = ap.parse_args()
    if args.one:
        m, meth, ck = args.one
        warm, timed = (1, 2) if os.environ.get("BI_SMOKE") else (STEPS_WARM, STEPS_TIMED)
        print("RESULT " + json.dumps(run_one(m, meth, ck == "1", warm, timed)), flush=True)
        return

    from common.bench import save_table
    models = MODELS[:1] if args.smoke else MODELS
    rows = []
    for m in models:
        for meth in METHODS:
            for ck in (True, False):
                p = predict(m, meth, ck)
                row = {"model": m.split("/")[1], "method": meth, "grad ckpt": "on" if ck else "off", **p}
                if p["predicted GB"] > BUDGET_GB:
                    row.update({"measured GB": None, "step s": None, "tokens/s": None, "note": f"skipped: > {BUDGET_GB} GB"})
                else:
                    env = dict(os.environ, **({"BI_SMOKE": "1"} if args.smoke else {}))
                    t0 = time.time()
                    r = subprocess.run([sys.executable, __file__, "--one", m, meth, "1" if ck else "0"],
                                       capture_output=True, text=True, env=env)
                    res = next((json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
                    if res is None:
                        err = (r.stderr.strip().splitlines() or ["?"])[-1][:120]
                        row.update({"measured GB": None, "step s": None, "tokens/s": None, "note": "failed: " + err})
                    else:
                        row.update({"measured GB": res["measured GB"], "step s": res["step s"],
                                    **{k: res[k] for k in res if k.startswith("peak ")},
                                    "tokens/s": res["tokens/s"], "note": f"loss {res['loss']:.2f}, {time.time() - t0:.0f}s"})
                rows.append(row)
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    if args.smoke:
        return
    keep = ["model", "method", "grad ckpt", "trainable M", "weights GB", "grads GB", "optimizer GB", "activations GB",
            "logits GB", "predicted GB", "measured GB", "peak forward GB", "peak backward GB", "peak optimizer GB",
            "step s", "tokens/s", "note"]
    save_table([{k: r.get(k) for k in keep} for r in rows], RES / "memory",
               f"Fine-tuning memory: predicted vs measured (batch {BATCH} x {SEQ} tokens, LoRA rank {RANK})", floatfmt=".2f")
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    labels, pred, meas = [], [], []
    for r in rows:
        if r["grad ckpt"] != "on":
            continue
        labels.append(f"{r['model'].replace('Qwen3-', '')}\n{r['method']}")
        pred.append(r["predicted GB"])
        meas.append(r["measured GB"] or 0)
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], pred, 0.4, label="predicted")
    ax.bar([i + 0.2 for i in x], meas, 0.4, label="measured (0 = skipped/failed)")
    ax.axhline(BUDGET_GB, color="red", ls="--", lw=1, label=f"{BUDGET_GB} GB working budget of 128 GB")
    ax.set_xticks(list(x), labels, fontsize=7)
    ax.set_ylabel("peak GPU memory (GB)")
    ax.set_title(f"Fine-tuning memory with gradient checkpointing (batch {BATCH} x {SEQ})")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RES / "memory.png", dpi=120)


if __name__ == "__main__":
    main()
