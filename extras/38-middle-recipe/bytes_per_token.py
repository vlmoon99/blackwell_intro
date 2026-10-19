"""Extra 38-middle-recipe: how many weight bytes one decode step reads, per checkpoint, and the time that takes at
GB10's measured read bandwidth, next to the measured time per token (lesson 38's 1-user benchmark).

Reads only the safetensors headers (no torch needed):
    python3 extras/38-middle-recipe/bytes_per_token.py
"""
import collections
import glob
import json
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.gb10 import READ_GBS  # noqa: E402

HF = pathlib.Path.home() / ".cache/huggingface/hub"
CKPT = {"own-tp1": ROOT / "models/qwen3.6-35b-a3b-own-nvfp4",
        "mid-tp1": ROOT / "models/qwen3.6-35b-a3b-mid-nvfp4",
        "midlm-tp1": ROOT / "models/qwen3.6-35b-a3b-midlm-nvfp4",
        "midlm8-tp1": ROOT / "models/qwen3.6-35b-a3b-midlm8-nvfp4",
        "moe-tp1": next(iter(sorted(HF.glob("models--nvidia--Qwen3.6-35B-A3B-NVFP4/snapshots/*"))), None)}
SPEED = {"own-tp1": ROOT / "lessons/38-capstone/results/raw/own-tp1.json",
         "mid-tp1": ROOT / "lessons/38-capstone/results/raw/mid-tp1.json",
         "midlm-tp1": ROOT / "lessons/38-capstone/results/raw/midlm-tp1.json",
         "midlm8-tp1": ROOT / "lessons/38-capstone/results/raw/midlm8-tp1.json",
         "moe-tp1": ROOT / "lessons/36-parallel-inference/results/raw/moe-tp1.json"}
ACTIVE = 8 / 256   # routed experts used per token (num_experts_per_tok / num_experts)


def group(name):
    for key, g in ((".experts.", "experts"), ("shared_expert", "shared"), ("self_attn", "attention"),
                   ("linear_attn", "attention"), ("lm_head", "lm_head"), ("embed", "embed"),
                   ("visual", "vision"), ("mtp", "mtp")):
        if key in name:
            return g
    return "norms etc."


def sizes(folder):
    total = collections.Counter()
    for f in glob.glob(f"{folder}/*.safetensors"):
        with open(f, "rb") as fh:
            header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        for k, v in header.items():
            if k != "__metadata__":
                total[group(k)] += v["data_offsets"][1] - v["data_offsets"][0]
    return {k: v / 1e9 for k, v in total.items()}


rows = []
for label, folder in CKPT.items():
    if folder is None or not pathlib.Path(folder).exists():
        print(f"{label}: checkpoint not found, skipped")
        continue
    s = sizes(folder)
    # one decode step reads: the active experts, all attention + shared experts + lm_head + norms.
    # The embedding is a lookup (one row) and vision / MTP are not used for text decode.
    read = (s["experts"] * ACTIVE + s["attention"] + s["shared"] + s["lm_head"] + s["norms etc."])
    itl = next(r["ITL ms (median)"] for r in json.loads(SPEED[label].read_text())["rounds"] if r["users"] == 1)
    bound = read / READ_GBS * 1e3
    rows.append({"checkpoint": label, "attention GB": round(s["attention"], 2), "lm_head GB": round(s["lm_head"], 2),
                 "experts read GB": round(s["experts"] * ACTIVE, 2), "read per token GB": round(read, 2),
                 "bound ms": round(bound, 1), "measured ms": round(itl, 1), "measured / bound": round(itl / bound, 2)})

cols = list(rows[0])
print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(str(r[c]) for c in cols) + " |")
(pathlib.Path(__file__).parent / "bytes_per_token.json").write_text(json.dumps(rows, indent=1))
