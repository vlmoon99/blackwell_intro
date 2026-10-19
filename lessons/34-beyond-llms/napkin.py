"""Lesson 34 · (d) Napkin maths: every workload of this lesson on lesson 02's roofline, and a video-model estimate.

    uv run -q lessons/34-beyond-llms/napkin.py         # CPU only, a second

Intensity = FLOPs per byte of WEIGHTS read per call (activations ignored: they are small next to the weights
for all of these except long-video attention). Ridge point = peak FLOPS / bandwidth: left of it a workload waits
for memory, right of it for the tensor cores (lesson 02, → 06.10).
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

RES = pathlib.Path(__file__).resolve().parent / "results"
PEAK = max(r["TFLOPS"] for r in json.loads((ROOT / "lessons/02-roofline/results/matmul_sweep.json").read_text())) * 1e12
BW = 245e9        # measured read bandwidth, lesson 16

# (name, FLOPs per call, weight bytes read per call). BF16 weights = 2 bytes per parameter.
W = [
    ("LLM decode, 1 user (Qwen3-8B)", 2 * 6.95e9 * 1, 2 * 6.95e9),
    ("LLM decode, 32 users (Qwen3-8B)", 2 * 6.95e9 * 32, 2 * 6.95e9),
    ("LLM prefill, 512 tokens (Qwen3-8B)", 2 * 6.95e9 * 512, 2 * 6.95e9),
    ("Embedding batch, 64 x 300 tokens (0.6B)", 2 * 0.44e9 * 64 * 300, 2 * 0.44e9),
    ("Whisper encoder, 30 s audio (0.64B)", 2 * 0.64e9 * 1500, 2 * 0.64e9),
    ("SDXL UNet, 1 step, 512 px (2.6B)", 1.589e12, 2 * 2.567e9),   # FLOPs counted in diffusion.py
    ("SDXL UNet, 1 step, 1024 px (2.6B)", 4 * 1.589e12, 2 * 2.567e9),  # replaced by the measured count if available
]
_d = pathlib.Path(__file__).resolve().parent / "results" / "diffusion.json"
if _d.exists():   # attention grows faster than the pixel count, so use what diffusion.py counted
    for r in json.loads(_d.read_text()):
        if r["size"] == "1024x1024":
            W[-1] = (W[-1][0], r["unet TFLOP per image-step"] * 1e12, W[-1][2])

# Video DiT estimate: Wan2.1 text-to-video (published configs). Latent: VAE compresses 4x in time, 8x8 in space;
# the DiT patchifies 1x2x2. 81 frames -> 21 latent frames.
VIDEO = [  # name, params, layers, width, height x width px
    ("Wan2.1 1.3B, 480p, 81 frames", 1.3e9, 30, 1536, (480, 832)),
    ("Wan2.1 14B, 720p, 81 frames", 14e9, 40, 5120, (720, 1280)),
]
STEPS, CFG = 50, 2


def main():
    RES.mkdir(exist_ok=True)
    ridge = PEAK / BW
    rows = []
    for name, fl, by in W:
        inten = fl / by
        t = max(fl / PEAK, by / BW)
        rows.append({"workload": name, "GFLOP per call": fl / 1e9, "weight GB": by / 1e9, "FLOP per byte": inten,
                     "bound by": "memory" if inten < ridge else "compute", "napkin ms per call": 1e3 * t})
    save_table(rows, RES / "roofline", f"On the GB10 roofline (peak {PEAK / 1e12:.1f} TFLOPS BF16 from lesson 02, "
               f"{BW / 1e9:.0f} GB/s, ridge {ridge:.0f} FLOP/byte)", floatfmt=".1f")

    vrows = []
    for name, n, layers, d, (h, w) in VIDEO:
        tokens = 21 * (h // 16) * (w // 16)
        lin = 2 * n * tokens
        attn = 4 * layers * d * tokens ** 2              # QK^T and PV, full attention over all frames
        total = (lin + attn) * CFG * STEPS
        vrows.append({"model": name, "latent tokens": tokens, "TFLOP per step (linear)": lin / 1e12,
                      "TFLOP per step (attention)": attn / 1e12, "attention share": attn / (lin + attn),
                      "PFLOP total (50 steps, CFG)": total / 1e15,
                      "minutes at peak": total / PEAK / 60, "minutes at 60% of peak": total / (0.6 * PEAK) / 60})
    save_table(vrows, RES / "video_napkin", "Video generation, napkin estimate (not measured)", floatfmt=".2f")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = [10 ** (i / 20) for i in range(-20, 121)]
    ax.plot(x, [min(PEAK, v * BW) / 1e12 for v in x], "k-", lw=1)
    ax.axvline(ridge, color="gray", ls=":", lw=1)
    for r in rows:
        y = min(PEAK, r["FLOP per byte"] * BW) / 1e12
        ax.plot(r["FLOP per byte"], y, "o")
        ax.annotate(r["workload"].split(" (")[0], (r["FLOP per byte"], y), textcoords="offset points",
                    xytext=(4, -10), fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("FLOP per byte of weights"); ax.set_ylabel("attainable TFLOPS")
    ax.set_title("Same GPU, different limits: where each workload sits")
    plt.tight_layout()
    plt.savefig(RES / "roofline.png", dpi=120)


if __name__ == "__main__":
    main()
