"""Lesson 38: our own recipe for Qwen3.6-35B-A3B, with ModelOpt (bi-modelopt image from lesson 17).

NVIDIA's checkpoint (nvidia/Qwen3.6-35B-A3B-NVFP4) is already a mixed recipe: experts and shared experts in
NVFP4 weights-only, the attention projections in FP8, and an FP8 KV cache. Lesson 20 measured that attention
(k/v especially) is the most fragile per byte, and lesson 26 that NVIDIA's FP8 KV cache costs quality. So ours:

    experts + shared experts : NVFP4, weights only (W4A16)   -> almost all the bytes of an MoE live here
    attention, linear attention, router, vision, lm_head : BF16
    KV cache : BF16

Runs inside bi-modelopt (see quantize_own.sh), on the Spark that has the BF16 checkpoint (~70 GB):
    python3 lessons/38-capstone/quantize_own.py --out models/qwen3.6-35b-a3b-own-nvfp4
"""
import argparse
import copy
import json
import pathlib
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint

BASE = "Qwen/Qwen3.6-35B-A3B"


def recipe_mid():
    """Extra (extras/38-middle-recipe): experts NVFP4 weights-only as before, but the attention and linear-attention
    projections in FP8 (weights and inputs, per tensor), which is NVIDIA's choice: half of BF16's bytes per token.
    lm_head, router, vision stay BF16; KV cache BF16 (NVIDIA's is FP8)."""
    cfg = copy.deepcopy(mtq.W4A16_NVFP4_CFG)
    fp8 = {"num_bits": (4, 3), "axis": None}
    for part in ("*self_attn*", "*linear_attn*"):
        cfg["quant_cfg"].append({"quantizer_name": part + "weight_quantizer", "cfg": fp8, "enable": True})
        cfg["quant_cfg"].append({"quantizer_name": part + "input_quantizer", "cfg": fp8, "enable": True})
    for pattern in ("*linear_attn.in_proj_a*", "*linear_attn.in_proj_b*", "*linear_attn.conv1d*", "*visual*",
                    "*lm_head*", "*mlp.gate*", "*shared_expert_gate*", "*mtp*"):
        cfg["quant_cfg"].append({"quantizer_name": pattern, "enable": False})
    return cfg


def recipe_midlm():
    """Extra (extras/38-middle-recipe, section 5): the middle recipe plus lm_head in NVFP4 weights-only (blocks of 16),
    exactly NVIDIA's lm_head format. Rules are ordered, so this one overrides the "*lm_head*" disable above it."""
    cfg = recipe_mid()
    nvfp4_w = next(r["cfg"] for r in cfg["quant_cfg"] if r.get("quantizer_name") == "*weight_quantizer")
    cfg["quant_cfg"].append({"quantizer_name": "*lm_head.weight_quantizer", "cfg": nvfp4_w, "enable": True})
    return cfg


def recipe_midlm8():
    """Extra (extras/38-middle-recipe, section 6): the middle recipe plus lm_head in FP8 (E4M3, per tensor, weights and
    inputs), the same format as the attention projections: half of BF16's bytes instead of NVFP4's quarter."""
    cfg = recipe_mid()
    fp8 = {"num_bits": (4, 3), "axis": None}
    cfg["quant_cfg"].append({"quantizer_name": "*lm_head.weight_quantizer", "cfg": fp8, "enable": True})
    cfg["quant_cfg"].append({"quantizer_name": "*lm_head.input_quantizer", "cfg": fp8, "enable": True})
    return cfg


def recipe():
    """W4A16_NVFP4 (NVFP4 weights, blocks of 16, BF16 activations: what NVIDIA uses for the experts), then switch
    the attention layers back off. quant_cfg is an ordered list of rules; later rules override earlier ones."""
    cfg = copy.deepcopy(mtq.W4A16_NVFP4_CFG)
    for pattern in ("*self_attn*", "*linear_attn*", "*visual*", "*lm_head*", "*mlp.gate*", "*shared_expert_gate*", "*mtp*"):
        cfg["quant_cfg"].append({"quantizer_name": pattern, "enable": False})
    return cfg


def load_lean(repo):
    """from_pretrained needed ~2x the model's 67 GiB on GB10 (one memory pool for CPU and GPU) and was killed.
    The checkpoint already stores the experts stacked exactly like the model's parameters, so: build the model
    directly on the GPU once, then copy the tensors in one at a time. Peak = the model + one tensor."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig
    d = pathlib.Path(snapshot_download(repo))
    cfg = AutoConfig.from_pretrained(repo)
    with torch.device("cuda"):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16, experts_implementation="eager")
    params = dict(model.named_parameters())
    files = sorted(set(json.loads((d / "model.safetensors.index.json").read_text())["weight_map"].values()))
    loaded, skipped = set(), []
    with torch.no_grad():
        for fn in files:
            with safe_open(str(d / fn), "pt", device="cuda") as f:
                for k in f.keys():
                    if k not in params:
                        skipped.append(k)             # mtp.* (multi-token prediction head): not part of this class
                        continue
                    t = f.get_tensor(k)
                    assert t.shape == params[k].shape, (k, t.shape, params[k].shape)
                    params[k].copy_(t)
                    loaded.add(k)
                    del t
            print(f"  {fn}: {len(loaded)}/{len(params)} params, {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
    missing = [k for k in params if k not in loaded]
    if "lm_head.weight" in missing and cfg.get_text_config().tie_word_embeddings:
        missing.remove("lm_head.weight")
    assert not missing, f"not in the checkpoint: {missing[:5]} ({len(missing)})"
    print(f"skipped {len(skipped)} checkpoint tensors (e.g. {skipped[:2]})", flush=True)
    return model.eval()


def calib_batches(tok, n, seq_len, bs):
    """Chat text, the same set lessons 18 and 20 calibrate on."""
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{n}]")
    texts = [tok.apply_chat_template(ex["messages"], tokenize=False) for ex in ds]
    for i in range(0, n, bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", truncation=True, max_length=seq_len, padding=True)
        yield enc["input_ids"].cuda(), enc["attention_mask"].cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", choices=("own", "mid", "midlm", "midlm8"), default="own")
    ap.add_argument("--calib-size", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--stats", default="lessons/38-capstone/results/quant_own.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.pad_token or tok.eos_token
    # experts_implementation="eager": the 256 experts live in two 3-D tensors per layer, and ModelOpt can only
    # quantize them per expert when the forward calls F.linear once per expert (the eager path). The faster
    # grouped_mm path would run fine and silently leave every expert in BF16.
    model = load_lean(BASE)
    t_load = time.time() - t0
    print(f"loaded in {t_load:.0f}s: {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated, "
          f"{torch.cuda.memory_reserved() / 2**30:.1f} GiB reserved", flush=True)
    batches = list(calib_batches(tok, args.calib_size, args.seq_len, args.batch_size))

    def forward_loop(m):
        with torch.no_grad():
            for ids, mask in batches:
                m(input_ids=ids, attention_mask=mask)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = mtq.quantize(model, {"own": recipe, "mid": recipe_mid, "midlm": recipe_midlm, "midlm8": recipe_midlm8}[args.recipe](), forward_loop)
    t_q = time.time() - t0
    from modelopt.torch.quantization.nn import TensorQuantizer
    enabled = sum(1 for n, q in model.named_modules()
                  if "weight_quantizer" in n and isinstance(q, TensorQuantizer) and q.is_enabled)
    print("weight quantizers enabled:", enabled, flush=True)
    assert enabled > 40 * 256, "experts were not quantized (expected one weight quantizer per expert)"
    mtq.print_quant_summary(model) if hasattr(mtq, "print_quant_summary") else None

    msg = [{"role": "user", "content": "In one sentence, what is a mixture-of-experts model?"}]
    ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    with torch.no_grad():
        out = model.generate(ids.cuda(), attention_mask=torch.ones_like(ids).cuda(), max_new_tokens=40, do_sample=False)
    preview = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    t0 = time.time()
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=args.out)
    tok.save_pretrained(args.out)
    try:                                                      # keep the processor files so vLLM sees the same model
        AutoProcessor.from_pretrained(BASE).save_pretrained(args.out)
    except Exception as e:  # noqa: BLE001
        print("processor not saved:", e)
    t_x = time.time() - t0
    size = sum(f.stat().st_size for f in pathlib.Path(args.out).glob("*.safetensors")) / 1e9
    stats = {"base": BASE, "recipe": {"own": "experts + shared experts NVFP4 W4A16; attention, router, vision, lm_head BF16; KV BF16",
                                       "mid": "experts + shared experts NVFP4 W4A16; attention + linear-attention projections FP8 (W8A8); router, vision, lm_head BF16; KV BF16",
                                       "midlm": "experts + shared experts + lm_head NVFP4 W4A16; attention + linear-attention projections FP8 (W8A8); router, vision BF16; KV BF16",
                                       "midlm8": "experts + shared experts NVFP4 W4A16; attention + linear-attention projections + lm_head FP8 (W8A8); router, vision BF16; KV BF16"}[args.recipe],
             "calib": f"{args.calib_size} x {args.seq_len} tokens ultrachat", "load_s": round(t_load, 1),
             "quantize_s": round(t_q, 1), "export_s": round(t_x, 1), "weight_quantizers_enabled": enabled,
             "peak_gpu_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1), "size_GB": round(size, 2),
             "preview": preview}
    pathlib.Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.stats).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
