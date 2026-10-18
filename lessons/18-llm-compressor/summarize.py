"""Lesson 18: collect the per-run JSON files into tables + checkpoints.json (no GPU needed).
    python3 lessons/18-llm-compressor/summarize.py
"""
import json
import pathlib

RES = pathlib.Path(__file__).resolve().parent / "results"
ORDER = ["w4a16_rtn", "w4a16_gptq", "nvfp4a16", "nvfp4", "fp8_dynamic"]
LABEL = {
    "bf16": "BF16 (original)",
    "w4a16_rtn": "W4A16 INT4 g128, round-to-nearest",
    "w4a16_gptq": "W4A16 INT4 g128, GPTQ",
    "nvfp4a16": "NVFP4 weights, BF16 activations",
    "nvfp4": "NVFP4 weights + activations (W4A4)",
    "fp8_dynamic": "FP8 weights (per channel) + dynamic FP8 activations (per token)",
}


def md_table(rows):
    keys = list(rows[0])
    out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    out += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(out) + "\n"


quant = {s: json.loads((RES / f"quant_{s}.json").read_text()) for s in ORDER if (RES / f"quant_{s}.json").exists()}
rows = [{
    "scheme": LABEL[s],
    "calibration": q["calibration"],
    "quantize time (s)": q["quantize s"],
    "peak GPU memory (GB)": q["peak GPU memory GB"],
    "peak machine memory added (GB)": q.get("peak machine memory added GB", "-"),
    "size on disk (GB)": q["size on disk GB"],
} for s, q in quant.items()]
if rows:
    (RES / "quantize.md").write_text("### Quantizing Qwen3-8B with llm-compressor 0.13.0\n\n" + md_table(rows))

ckpts = [{"name": "bf16", "path": "Qwen/Qwen3-8B", "scheme": "BF16", "size_gb": 16.38, "tool": "original"}]
ckpts += [{"name": s, "path": q["checkpoint"], "scheme": LABEL[s], "size_gb": q["size on disk GB"],
           "tool": "llm-compressor 0.13.0"} for s, q in quant.items()]
(RES / "checkpoints.json").write_text(json.dumps(ckpts, indent=2))

vrows = []
for s in ["bf16"] + ORDER:
    f = RES / f"vllm_{s}.json"
    if not f.exists():
        continue
    v = json.loads(f.read_text())
    kern = RES / f"vllm_kernels_{s}.txt"
    vrows.append({"checkpoint": LABEL[s], "decode tok/s (1 stream)": v["decode tok/s (1 stream)"],
                  **{f"answer {i + 1}": a[:60] for i, a in enumerate(v["answers"])}})
if vrows:
    (RES / "vllm.md").write_text("### vLLM sanity check (greedy, thinking off) and single-stream decode speed\n\n"
                                 + md_table(vrows))
print((RES / "quantize.md").read_text() if rows else "no quant results yet")
print((RES / "vllm.md").read_text() if vrows else "no vllm results yet")
