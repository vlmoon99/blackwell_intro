"""Lesson 17: post-training quantization of a Hugging Face model with NVIDIA ModelOpt.

Runs inside the bi-modelopt container (see quantize.sh):
    python3 quantize.py --model Qwen/Qwen3-8B --qformat nvfp4 --out models/Qwen3-8B-NVFP4-modelopt

The whole ModelOpt flow is three calls:
    1. mtq.quantize(model, CONFIG, forward_loop)   insert quantizers, run calibration data through
    2. (the model now *simulates* the format: "fake quant" in BF16)
    3. export_hf_checkpoint(model, export_dir)      write real low-bit weights + scales + a quant config
"""
import argparse
import json
import pathlib
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint

CONFIGS = {
    "fp8": mtq.FP8_DEFAULT_CFG,          # FP8 E4M3 weights + activations, one scale per tensor
    "nvfp4": mtq.NVFP4_DEFAULT_CFG,      # FP4 E2M1 weights + activations, FP8 scale per 16 values
    "nvfp4_awq": mtq.NVFP4_AWQ_LITE_CFG, # same format, plus AWQ: per-channel pre-scaling searched on calibration data
}


def calib_batches(tok, n, seq_len, batch_size):
    """n articles from cnn_dailymail (what ModelOpt's own examples use), cut to seq_len tokens."""
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train")
    texts = [t for t in ds.shuffle(seed=0).select(range(n))["article"]]
    for i in range(0, n, batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", truncation=True, max_length=seq_len, padding=True)
        yield enc["input_ids"].cuda(), enc["attention_mask"].cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--qformat", choices=CONFIGS, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-size", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--stats", required=True, help="json file to write timings and memory to")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    t_load = time.time() - t0

    batches = list(calib_batches(tok, args.calib_size, args.seq_len, args.batch_size))

    def forward_loop(m):
        # Calibration: just run data through. The quantizers watch the activations
        # (amax per tensor / per block) and, for AWQ, search per-channel scales.
        with torch.no_grad():
            for ids, mask in batches:
                m(input_ids=ids, attention_mask=mask)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = mtq.quantize(model, CONFIGS[args.qformat], forward_loop)
    torch.cuda.synchronize()
    t_calib = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    n_q = sum(1 for n, mod in model.named_modules() if n.endswith("weight_quantizer") and mod.is_enabled)
    n_lin = sum(1 for mod in model.modules() if isinstance(mod, torch.nn.Linear))

    # A quick look: the quantized (simulated) model still has to talk sensibly.
    msg = [{"role": "user", "content": "In one sentence, what is a GPU?"}]
    ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    with torch.no_grad():
        out = model.generate(ids.cuda(), attention_mask=torch.ones_like(ids).cuda(), max_new_tokens=40, do_sample=False)
    preview = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    t0 = time.time()
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=args.out)
    tok.save_pretrained(args.out)
    t_export = time.time() - t0

    size_gb = sum(f.stat().st_size for f in pathlib.Path(args.out).glob("*.safetensors")) / 1e9
    stats = {"qformat": args.qformat, "calib_samples": args.calib_size, "calib_seq_len": args.seq_len,
             "load_s": round(t_load, 1), "calibrate_s": round(t_calib, 1), "export_s": round(t_export, 1),
             "peak_gpu_mem_GB": round(peak_gb, 1), "quantized_linears": n_q, "all_linears": n_lin,
             "weights_GB": round(size_gb, 2), "preview": preview}
    pathlib.Path(args.stats).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
