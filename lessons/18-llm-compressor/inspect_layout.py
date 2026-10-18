"""Lesson 18: what is actually stored for one layer, in each checkpoint (reads safetensors headers only).
    python3 lessons/18-llm-compressor/inspect_layout.py
Compares llm-compressor's checkpoints with ModelOpt's from lesson 17, if they exist.
"""
import glob
import json
import pathlib
import struct

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = pathlib.Path(__file__).resolve().parent / "results"
LAYER = "model.layers.0.mlp.down_proj."  # BF16 weight: [4096, 12288]
CKPTS = [
    ("llm-compressor", "W4A16 GPTQ", "models/qwen3-8b-w4a16_gptq"),
    ("llm-compressor", "NVFP4 (W4A4)", "models/qwen3-8b-nvfp4"),
    ("llm-compressor", "FP8 dynamic", "models/qwen3-8b-fp8_dynamic"),
    ("ModelOpt (lesson 17)", "NVFP4", "models/Qwen3-8B-NVFP4-modelopt"),
    ("ModelOpt (lesson 17)", "FP8", "models/Qwen3-8B-FP8-modelopt"),
]


def header(d: pathlib.Path) -> dict:
    out = {}
    for f in sorted(glob.glob(str(d / "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            out.update({k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"})
    return out


lines = ["### What is stored for `" + LAYER + "*` (BF16 original: weight BF16 [4096, 12288])\n",
         "| tool | scheme | tensor | dtype | shape |", "|---|---|---|---|---|"]
for tool, scheme, rel in CKPTS:
    d = ROOT / rel
    if not d.exists():
        continue
    for k, v in sorted(header(d).items()):
        if k.startswith(LAYER):
            lines.append(f"| {tool} | {scheme} | `{k[len(LAYER):]}` | {v['dtype']} | {v['shape']} |")
RES.mkdir(exist_ok=True)
(RES / "layout.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
