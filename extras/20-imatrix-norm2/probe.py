"""Extra for lesson 20 E: why does llm-compressor's imatrix_mse break with norm=2 but not with norm=3?

Runs llm-compressor's own scale search (observers/imatrix.py `_grid_search`) on a few Qwen3-8B layers with the
importance collected the way the observer collects it (E[x^2] per input channel on ultrachat), for norm 2 and 3,
and scores each result by the importance-weighted error. Also compares with the scales stored in the checkpoints.

    bash extras/20-imatrix-norm2/run.sh          # bi-llmc image, ~5 min
"""
import json
import sys

import torch
from compressed_tensors.quantization import preset_name_to_scheme
from compressed_tensors.quantization.lifecycle import fake_quantize
from compressed_tensors.quantization.utils import calculate_qparams
from compressed_tensors.utils import patch_attr
from compressed_tensors.quantization import QuantizationStrategy
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor.observers.helpers import flatten_for_calibration
from llmcompressor.observers.imatrix import _grid_search

MODEL = "Qwen/Qwen3-8B"
LAYERS = ["model.layers.1.mlp.gate_proj", "model.layers.1.mlp.up_proj", "model.layers.3.mlp.gate_proj",
          "model.layers.20.mlp.gate_proj", "model.layers.1.self_attn.k_proj"]
CKPTS = {"norm2 (broken)": "models/qwen3-8b-own-imatrix-a16", "norm3": "models/qwen3-8b-own-imatrix-a16-norm3",
         "max/6 (lesson 18)": "models/qwen3-8b-nvfp4a16"}

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
mods = dict(model.named_modules())
imp = {n: torch.zeros(mods[n].in_features, device="cuda") for n in LAYERS}
cnt = {"n": 0}


def mk(n):
    def hook(m, a):
        x = a[0].float()
        imp[n].add_(x.pow(2).reshape(-1, x.shape[-1]).sum(0))
    return hook


hs = [mods[n].register_forward_pre_hook(mk(n)) for n in LAYERS]
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:64]")
with torch.no_grad():
    for ex in ds:
        ids = tok(tok.apply_chat_template(ex["messages"], tokenize=False), return_tensors="pt",
                  truncation=True, max_length=2048, add_special_tokens=False).input_ids.cuda()
        model(ids)
        cnt["n"] += ids.numel()
for h in hs:
    h.remove()

args = preset_name_to_scheme("NVFP4A16", targets=["Linear"]).weights


def fq(observed, mn, mx):
    """The same fake quantization the search uses (no global scale, FP32 block scales)."""
    scales, zps = calculate_qparams(min_vals=mn, max_vals=mx, quantization_args=args, global_scale=None)
    with patch_attr(args, "strategy", QuantizationStrategy.TOKEN):
        return fake_quantize(observed, scales.unsqueeze(-1), zps.unsqueeze(-1), args).float()


def stored(path, n):
    """Dequantize a stored layer (lesson 15's format; llm-compressor stores the global scale as a multiplier)."""
    sys.path.insert(0, "/work")
    from common.formats import fp4_decode, unpack_fp4
    with safe_open(f"/work/{path}/model.safetensors", "pt", device="cuda") as f:
        v = fp4_decode(unpack_fp4(f.get_tensor(n + ".weight_packed").view(torch.uint8))).float()
        s = f.get_tensor(n + ".weight_scale").float()
        g = f.get_tensor(n + ".weight_global_scale").float()
    R, C = v.shape
    return (v.view(R, C // 16, 16) * s.unsqueeze(-1) / g).view(R, C)


rows = []
for n in LAYERS:
    w = mods[n].weight.data
    i = imp[n] / cnt["n"]
    i = i / i.mean()
    observed = flatten_for_calibration(w, "weight", args)                     # (1, rows, blocks, 16)
    iw = flatten_for_calibration(i.unsqueeze(0).expand(w.shape[0], -1), "weight", args)
    wf = w.float()

    def score(wq):
        e2 = (wq - wf).pow(2)
        return {"plain": (e2.sum() / wf.pow(2).sum()).item(),
                "weighted": ((e2 * i).sum() / (wf.pow(2) * i).sum()).item()}
    row = {"layer": n, "max importance": round(i.max().item(), 1)}
    for norm in (2.0, 3.0):
        mn, mx = _grid_search(observed, args, 0.95, 5, 20, norm, importance_weights=iw)
        wq = fq(observed, mn, mx).reshape(w.shape)
        sh = (mx / observed.amax(dim=-1).squeeze(0).clamp_min(1e-12)).float()
        row[f"search norm {norm:g}"] = score(wq) | {"mean shrink": round(sh.mean().item(), 3)}
    for label, path in CKPTS.items():
        row[f"stored {label}"] = score(stored(path, n))
    rows.append(row)
    print(json.dumps(row), flush=True)
json.dump(rows, open("/work/extras/20-imatrix-norm2/probe.json", "w"), indent=1)
