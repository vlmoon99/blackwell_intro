"""Lesson 28: correctness checks before spending GPU time on training.

    uv run -q lessons/28-tiny-gpt/check.py       # ~1 min, small model
"""
from __future__ import annotations

import math
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from common.bench import save_table  # noqa: E402
from model import GPT, SIZES, apply_rope, n_params, rope_tables  # noqa: E402

dev = "cuda"
torch.manual_seed(0)


def main():
    rows = []
    c = SIZES["small"]
    model = GPT(c).to(dev)
    x = torch.randint(0, 256, (4, c.seq), device=dev)

    # 1. at init every byte is about equally likely: loss ≈ ln(256)
    with torch.no_grad():
        _, loss = model(x, x)
    rows.append({"check": "loss at init vs ln(256) = 5.545", "value": f"{loss.item():.3f}",
                 "ok": abs(loss.item() - math.log(256)) < 0.1})

    # 2. causal: changing token 300 must not change any prediction before position 300
    x2 = x.clone()
    x2[:, 300] = (x2[:, 300] + 1) % 256
    with torch.no_grad():
        d = (model(x)[:, :300] - model(x2)[:, :300]).abs().max().item()
        after = (model(x)[:, 300:] - model(x2)[:, 300:]).abs().max().item()
    rows.append({"check": "causal: max change before the edited token (must be 0)", "value": f"{d:.2e}", "ok": d == 0})
    rows.append({"check": "... and after it (must be > 0)", "value": f"{after:.2e}", "ok": after > 0})

    # 3. RoPE: q·k depends only on the distance between positions
    cos, sin = rope_tables(64, 64, 10000.0, dev)
    q, k = torch.randn(1, 1, 1, 64, device=dev), torch.randn(1, 1, 1, 64, device=dev)
    def score(i, j):
        qi = apply_rope(q.expand(1, 1, 64, 64).contiguous(), cos, sin)[0, 0, i]
        kj = apply_rope(k.expand(1, 1, 64, 64).contiguous(), cos, sin)[0, 0, j]
        return (qi * kj).sum().item()
    diff = abs(score(10, 3) - score(50, 43))
    rows.append({"check": "RoPE: score(10,3) - score(50,43), same distance", "value": f"{diff:.2e}", "ok": diff < 1e-3})

    # 4. the model can learn: overfit one batch
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    xb = torch.randint(0, 256, (2, 128), device=dev)
    for _ in range(150):
        with torch.autocast("cuda", torch.bfloat16):
            _, l = model(xb[:, :-1], xb[:, 1:])
        l.backward()
        opt.step()
        opt.zero_grad()
    rows.append({"check": "overfit one batch of random bytes, 150 steps, lr 1e-3 (loss → ~0)", "value": f"{l.item():.3f}",
                 "ok": l.item() < 0.1})

    # 5. torch.compile gives the same numbers as eager
    m = GPT(SIZES["tiny"]).to(dev)
    xs = torch.randint(0, 256, (2, 256), device=dev)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        a = m(xs).float()
        try:
            b = torch.compile(m)(xs).float()
            err, ok = (a - b).abs().max().item(), None
            ok = err < 0.1
            val = f"{err:.2e}"
        except Exception as e:  # report, don't crash: train.py has --no-compile
            val, ok = f"compile failed: {type(e).__name__}", False
    rows.append({"check": "torch.compile vs eager, max logit diff (BF16)", "value": val, "ok": ok})

    rows.append({"check": "parameters (non-embedding) per size", "ok": True,
                 "value": ", ".join(f"{k} {n_params(GPT(v)) / 1e6:.1f} M" for k, v in SIZES.items())})
    save_table(rows, HERE / "results" / "check", "Correctness checks")
    assert all(r["ok"] for r in rows), "a check failed"


if __name__ == "__main__":
    main()
