"""Lesson 17: make the NVFP4 + AWQ checkpoint loadable in vLLM.

ModelOpt folds AWQ's per-channel scales into the RMSNorm before q/k/v and gate/up, but it can't do that
for o_proj (its input is the attention output, and the 4 query heads that share one KV head have
different scales). So it exports `o_proj.pre_quant_scale` and `quant_algo: NVFP4_AWQ`, which vLLM
refuses. Two ways out, both measured here:

  1. fold:  y = W_q · (x ⊙ s) = (W_q · diag(s)) · x, then quantize W_q · diag(s) again (rounds twice)
  2. swap:  take o_proj (weights, scales, input_scale) from the plain NVFP4 checkpoint

We keep 2 (one rounding, calibrated input scale). The other 216 linears keep their AWQ weights.

    uv run -q --with safetensors lessons/17-modelopt/fold_awq.py
"""
import json
import pathlib
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.formats import nvfp4_dequantize, nvfp4_quantize  # noqa: E402

SRC = ROOT / "models/Qwen3-8B-NVFP4-AWQ-modelopt"
PLAIN = ROOT / "models/Qwen3-8B-NVFP4-modelopt"
DST = ROOT / "models/Qwen3-8B-NVFP4-AWQ-folded-modelopt"
BF16 = next((pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots").glob("*"))
RES = pathlib.Path(__file__).resolve().parent / "results"
dev = "cpu"   # small job; keeps the GPU free for timing runs


def bf16_weight(name: str) -> torch.Tensor:
    idx = json.loads((BF16 / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open
    with safe_open(BF16 / idx[name], "pt") as f:
        return f.get_tensor(name)


def main():
    sd = load_file(SRC / "model.safetensors")
    plain = load_file(PLAIN / "model.safetensors")
    prefixes = sorted({k[: -len("pre_quant_scale")] for k in sd if k.endswith("pre_quant_scale")})
    print(f"{len(prefixes)} layers with pre_quant_scale: {prefixes[0]} ...")
    rows = []
    for p in prefixes:
        s = sd.pop(p + "pre_quant_scale").float().to(dev)
        packed = sd[p + "weight"].to(dev).view(torch.float4_e2m1fn_x2)
        w_q = nvfp4_dequantize(packed, sd[p + "weight_scale"].to(dev), sd[p + "weight_scale_2"].float().to(dev))
        w_eff = w_q * s[None, :]                       # fold the activation scale into the columns
        new_p, new_bs, new_g = nvfp4_quantize(w_eff)      # way 1, only measured
        for t in ("weight", "weight_scale", "weight_scale_2", "input_scale"):   # way 2, kept
            sd[p + t] = plain[p + t]
        if p.startswith("model.layers.0.") or p.startswith("model.layers.35."):
            w0 = bf16_weight(p + "weight").float().to(dev)
            err = lambda a: ((a - w0).norm() / w0.norm()).item()
            rows.append({"layer": p + "weight", "dequant(W_q) alone vs BF16": f"{100 * err(w_q):.1f}%",
                         "dequant(W_q)·s vs BF16": f"{100 * err(w_eff):.1f}%",
                         "1. fold + quantize again vs BF16": f"{100 * err(nvfp4_dequantize(new_p, new_bs, new_g)):.1f}%",
                         "2. plain NVFP4 o_proj vs BF16": f"{100 * err(nvfp4_dequantize(plain[p + 'weight'].view(torch.float4_e2m1fn_x2), plain[p + 'weight_scale'], plain[p + 'weight_scale_2'].float())):.1f}%"})
            print(rows[-1])

    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("*.safetensors"))
    save_file(sd, DST / "model.safetensors", metadata={"format": "pt"})
    cfg = json.loads((DST / "hf_quant_config.json").read_text())
    cfg["quantization"].update(quant_algo="NVFP4", pre_quant_scale=False)
    (DST / "hf_quant_config.json").write_text(json.dumps(cfg, indent=4))
    c = json.loads((DST / "config.json").read_text())
    if "quantization_config" in c:
        c["quantization_config"]["quant_algo"] = "NVFP4"
        c["quantization_config"].pop("pre_quant_scale", None)
        (DST / "config.json").write_text(json.dumps(c, indent=2))
    RES.mkdir(exist_ok=True)
    (RES / "fold_awq.json").write_text(json.dumps(rows, indent=2))
    print("wrote", DST)


if __name__ == "__main__":
    main()
