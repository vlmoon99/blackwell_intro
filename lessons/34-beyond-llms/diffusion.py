"""Lesson 34 · (b) Image diffusion: SDXL-Turbo on GB10, and where the time goes.

    python3 lessons/34-beyond-llms/diffusion.py            # inside bi-beyond (run.sh), ~3 min
    python3 lessons/34-beyond-llms/diffusion.py --smoke    # one tiny run, nothing kept

A diffusion model starts from noise and runs the same big network (here a 2.6 B UNet) once per denoising
step on a small latent image (4 x 64 x 64 for a 512 px picture). SDXL-Turbo is distilled to work in 1-4 steps
(standard SDXL needs ~30-50). Then the VAE decoder turns the latent into pixels.
Weights: stabilityai/sdxl-turbo (non-commercial research license), BF16.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from collections import defaultdict

import torch
from diffusers import AutoPipelineForText2Image
from torch.utils.flop_counter import FlopCounterMode

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

RES = pathlib.Path(__file__).resolve().parent / "results"
PROMPT = "a photo of a small robot reading a book under a desk lamp, warm light, detailed"


def timed(module, name, acc):
    """Wrap module.forward (or .decode) so each call adds its GPU time to acc[name]."""
    attr = "decode" if name == "vae decode" else "forward"
    fn = getattr(module, attr)

    def wrapper(*args, **kw):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*args, **kw)
        torch.cuda.synchronize()
        acc[name] += time.perf_counter() - t
        acc[name + " calls"] += 1
        return out
    setattr(module, attr, wrapper)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", dtype=torch.bfloat16,
                                                     variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)
    acc = defaultdict(float)
    for mod, name in ((pipe.text_encoder, "text encoders"), (pipe.text_encoder_2, "text encoders"),
                      (pipe.unet, "unet"), (pipe.vae, "vae decode")):
        timed(mod, name, acc)

    # FLOPs of one UNet call at 512 px (latent 4 x 64 x 64), counted by PyTorch's FLOP counter
    def unet_flops(px):
        lat = torch.randn(1, 4, px // 8, px // 8, device="cuda", dtype=torch.bfloat16)
        emb, _, pooled, _ = pipe.encode_prompt(PROMPT, device="cuda", num_images_per_prompt=1,
                                               do_classifier_free_guidance=False)
        ids = torch.tensor([[px, px, 0, 0, px, px]], device="cuda", dtype=torch.bfloat16)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            pipe.unet(lat, torch.tensor([999], device="cuda"), encoder_hidden_states=emb,
                      added_cond_kwargs={"text_embeds": pooled, "time_ids": ids})
        return fc.get_total_flops()

    configs = [(512, 1, 1), (512, 4, 1), (512, 1, 4), (1024, 1, 1)] if not a.smoke else [(512, 1, 1)]
    rows = []
    for px, steps, batch in configs:
        flops = unet_flops(px)
        g = torch.Generator("cuda").manual_seed(0)
        pipe([PROMPT] * batch, num_inference_steps=steps, guidance_scale=0.0, height=px, width=px, generator=g)  # warm-up
        acc.clear()
        torch.cuda.reset_peak_memory_stats()
        reps = 1 if a.smoke else 5
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            img = pipe([PROMPT] * batch, num_inference_steps=steps, guidance_scale=0.0, height=px, width=px,
                       generator=g).images
        torch.cuda.synchronize()
        total = (time.perf_counter() - t0) / reps
        unet_s = acc["unet"] / reps
        rows.append({"size": f"{px}x{px}", "steps": steps, "batch": batch, "images/s": batch / total,
                     "s per call": total, "text encoders %": 100 * acc["text encoders"] / reps / total,
                     "unet %": 100 * unet_s / total, "vae decode %": 100 * acc["vae decode"] / reps / total,
                     "unet TFLOP per image-step": flops / 1e12,
                     "unet achieved TFLOPS": flops * batch * steps / unet_s / 1e12,
                     "peak GPU memory GB": torch.cuda.max_memory_allocated() / 1e9})
        print(rows[-1], flush=True)
        if not a.smoke and (px, steps, batch) == (512, 4, 1):
            RES.mkdir(exist_ok=True)
            img[0].save(RES / "sdxl_turbo_512_4steps.png")
    if not a.smoke:
        save_table(rows, RES / "diffusion", "SDXL-Turbo on GB10 (BF16, guidance off): time split and UNet throughput",
                   floatfmt=".2f")


if __name__ == "__main__":
    main()
