"""Lesson 06 · Chapter 06: Information theory.

  (a) a "teacher" (think: the BF16 model) and noisy "students" (think: quantized models):
      KL divergence, perplexity change, top-1 agreement, worst-token KL
  (b) how many bits do 4-bit codes really carry? The entropy of NVFP4 codes on a bell-shaped weight tensor
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
from tabulate import tabulate

from common.formats import nvfp4_quantize, unpack_fp4, FP4_VALUES

OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
dev = "cuda"
torch.manual_seed(0)
report = []


def table(rows, title, note=""):
    md = tabulate(rows, headers="keys", tablefmt="github")
    print(f"\n{title}\n{md}")
    report.append(f"### {title}\n\n{md}\n" + (f"\n{note}\n" if note else ""))


# ---------------------------------------------------------------- (a) KL vs BF16
V, T = 32000, 512
teacher = torch.randn(T, V, device=dev) * 2.0
top = torch.randint(0, V, (T, 5), device=dev)
teacher.scatter_(1, top, teacher.gather(1, top) + torch.tensor([14.0, 13.0, 12.5, 11.5, 11.0], device=dev))
logp = torch.log_softmax(teacher, -1)
p = logp.exp()
H_p = -(p * logp).sum(-1)  # entropy per position, nats
# "text" = tokens sampled from the teacher, so the teacher is the perfect model of it
targets = torch.multinomial(p, 1, generator=torch.Generator(device=dev).manual_seed(1)).squeeze(1)
ppl_teacher = math.exp(-logp.gather(1, targets[:, None]).mean().item())

rows = []
g = torch.Generator(device=dev).manual_seed(2)
for sigma in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
    student = teacher + sigma * torch.randn(T, V, device=dev, generator=g)
    logq = torch.log_softmax(student, -1)
    q = logq.exp()
    kl_pq = (p * (logp - logq)).sum(-1)  # KL(teacher || student): the standard quant metric
    kl_qp = (q * (logq - logp)).sum(-1)  # the reverse direction, to show asymmetry
    ce = -(p * logq).sum(-1)  # cross-entropy H(p, q)
    assert torch.allclose(ce - H_p, kl_pq, atol=1e-3)  # KL = H(p,q) - H(p)
    ppl = math.exp(-logq.gather(1, targets[:, None]).mean().item())
    rows.append({"logit noise σ": sigma, "mean KL(p‖q) nats": f"{kl_pq.mean().item():.4f}",
                 "mean KL(q‖p)": f"{kl_qp.mean().item():.4f}",
                 "p99 token KL": f"{kl_pq.quantile(0.99).item():.3f}", "max token KL": f"{kl_pq.max().item():.3f}",
                 "top-1 agreement": f"{(student.argmax(-1) == teacher.argmax(-1)).float().mean().item() * 100:.1f}%",
                 "perplexity": f"{ppl:.3f}", "Δ perplexity": f"{(ppl / ppl_teacher - 1) * 100:+.2f}%"})
table(rows, f"(a) Teacher vs noisy student: {T} positions × {V}-token vocab",
      f"Teacher entropy: mean {H_p.mean().item():.3f} nats = {H_p.mean().item() / math.log(2):.3f} bits per token. "
      f"Teacher perplexity on its own samples: {ppl_teacher:.3f}.")

# ---------------------------------------------------------------- (b) entropy of 4-bit codes
W = torch.randn(4096, 4096, device=dev) * 0.02  # bell-shaped, like a weight matrix
packed, _, _ = nvfp4_quantize(W)
codes = unpack_fp4(packed).flatten().long()
counts = torch.bincount(codes, minlength=16).float()
probs = counts / counts.sum()
H_nv = -(probs[probs > 0] * probs[probs > 0].log2()).sum().item()

scale = W.abs().max() / 7  # per-tensor INT4 for contrast: integers -7..7
int_codes = (W / scale).round().clamp(-7, 7).long() + 7
pc = torch.bincount(int_codes.flatten(), minlength=15).float()
pc = pc / pc.sum()
H_int = -(pc[pc > 0] * pc[pc > 0].log2()).sum().item()

mag_rows = []
mag = codes & 7
mc = torch.bincount(mag, minlength=8).float()
mc = mc / mc.sum()
for i in range(8):
    mag_rows.append({"FP4 magnitude": f"{FP4_VALUES[i].item():g}", "share of weights": f"{mc[i].item() * 100:.1f}%"})
table(mag_rows, "(b1) How often each FP4 magnitude is used (NVFP4 on a normal 4096×4096 weight)")

rows = [
    {"quantizer": "NVFP4 (scale per 16)", "bits stored per code": 4, "entropy of codes (bits)": f"{H_nv:.2f}",
     "unused capacity": f"{(1 - H_nv / 4) * 100:.0f}%"},
    {"quantizer": "INT4, one scale per tensor", "bits stored per code": 4, "entropy of codes (bits)": f"{H_int:.2f}",
     "unused capacity": f"{(1 - H_int / 4) * 100:.0f}%"},
]
table(rows, "(b2) Information actually carried by 4-bit codes",
      "Entropy is the lower bound on bits/code for a lossless entropy coder. Scale bits (NVFP4: +0.5 bit/value) are not counted here.")

(OUT / "06_information_theory.md").write_text("\n".join(report))
print(f"\nsaved {OUT / '06_information_theory.md'}")
