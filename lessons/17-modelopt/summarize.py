"""Lesson 17: collect quantize/sanity outputs into results tables (standard library only, runs on the host)."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
L = pathlib.Path(__file__).resolve().parent
RES = L / "results"
NAMES = {"fp8": "FP8", "nvfp4": "NVFP4", "nvfp4_awq": "NVFP4-AWQ"}


def table(rows):
    keys = list(rows[0])
    out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    out += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(out)


def dir_gb(p):
    return sum(f.stat().st_size for f in p.glob("*.safetensors")) / 1e9


def main():
    bf16 = json.loads((RES / "sanity_BF16.json").read_text()) if (RES / "sanity_BF16.json").exists() else None
    hub = next((ROOT.parent / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots").glob("*"), None) \
        if (ROOT.parent / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots").exists() else None
    bf16_gb = dir_gb(hub) if hub else 16.38

    quant_rows, speed_rows, ckpts, answers = [], [], [], {}
    if bf16:
        speed_rows.append({"model": "BF16 (original)", "weights GB": f"{bf16_gb:.2f}", "vLLM load s": bf16["load_s"],
                           "decode tok/s (1 stream)": bf16["decode_tok_s"], "× BF16": "1.00"})
        answers["BF16"] = bf16["answers"]
    for f, name in NAMES.items():
        q, s = RES / f"quant_{f}.json", RES / f"sanity_{name}.json"
        ck = ROOT / "models" / f"Qwen3-8B-{name}-modelopt"
        if not q.exists():
            continue
        q = json.loads(q.read_text())
        quant_rows.append({"format": name, "calibration": f"{q['calib_samples']} × {q['calib_seq_len']} tokens",
                           "calibrate s": q["calibrate_s"], "export s": q["export_s"],
                           "peak GPU memory GB": q["peak_gpu_mem_GB"],
                           "quantized linears": f"{q['quantized_linears']} / {q['all_linears']}",
                           "weights GB": f"{q['weights_GB']:.2f}", "vs BF16": f"{bf16_gb / q['weights_GB']:.2f}× smaller"})
        cfg = ck / "hf_quant_config.json"
        if cfg.exists():
            (RES / f"hf_quant_config_{name}.json").write_text(cfg.read_text())
        ckpts.append({"name": f"Qwen3-8B-{name}-modelopt", "path": f"models/Qwen3-8B-{name}-modelopt",
                      "tool": "ModelOpt", "format": name, "weights_GB": q["weights_GB"]})
        if s.exists() and "error" in json.loads(s.read_text()):
            ckpts[-1]["vllm_loads"] = False
            speed_rows.append({"model": name, "weights GB": f"{q['weights_GB']:.2f}", "vLLM load s": "refused",
                               "decode tok/s (1 stream)": "-", "× BF16": "-"})
            (RES / "vllm_error.txt").write_text(json.loads(s.read_text())["error"] + "\n")
        elif s.exists():
            ckpts[-1]["vllm_loads"] = True
            s = json.loads(s.read_text())
            speed_rows.append({"model": name, "weights GB": f"{q['weights_GB']:.2f}", "vLLM load s": s["load_s"],
                               "decode tok/s (1 stream)": s["decode_tok_s"],
                               "× BF16": f"{s['decode_tok_s'] / bf16['decode_tok_s']:.2f}" if bf16 else "-"})
            answers[name] = s["answers"]

    # NVFP4-AWQ with o_proj swapped for plain NVFP4 (fold_awq.py), so that vLLM loads it
    s = RES / "sanity_NVFP4-AWQ-folded.json"
    if s.exists() and bf16:
        s = json.loads(s.read_text())
        q = json.loads((RES / "quant_nvfp4_awq.json").read_text())
        speed_rows.append({"model": "NVFP4-AWQ, o_proj swapped (fold_awq.py)", "weights GB": f"{q['weights_GB']:.2f}",
                           "vLLM load s": s["load_s"], "decode tok/s (1 stream)": s["decode_tok_s"],
                           "× BF16": f"{s['decode_tok_s'] / bf16['decode_tok_s']:.2f}"})
        answers["NVFP4-AWQ-folded"] = s["answers"]
        ckpts.append({"name": "Qwen3-8B-NVFP4-AWQ-folded-modelopt", "path": "models/Qwen3-8B-NVFP4-AWQ-folded-modelopt",
                      "tool": "ModelOpt + fold_awq.py", "format": "NVFP4-AWQ", "weights_GB": q["weights_GB"],
                      "vllm_loads": True})

    md = "### Quantization (ModelOpt, Qwen3-8B)\n\n" + table(quant_rows) + "\n"
    if speed_rows:
        md += "\n### vLLM load and decode speed\n\n" + table(speed_rows) + "\n"
    (RES / "summary.md").write_text(md)
    (RES / "checkpoints.json").write_text(json.dumps(ckpts, indent=2))
    a = []
    for name, d in answers.items():
        a.append(f"## {name}\n")
        for p, t in d.items():
            a.append(f"**{p}**\n\n{t}\n")
    (RES / "answers.md").write_text("\n".join(a))
    print(md)


if __name__ == "__main__":
    main()
