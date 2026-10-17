"""Lesson 04: the precision ladder. The same 8192^3 matmul in
FP32 -> TF32 -> FP16 -> BF16 -> FP8 -> MXFP8 -> MXFP4 -> NVFP4: speed, power, and accuracy."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common.bench import PowerSampler, save_table, time_for
from common.formats import fp8_quantize, mx_quantize, nvfp4_quantize, to_blocked

HERE = pathlib.Path(__file__).parent
torch.manual_seed(0)
N = 8192
A32 = torch.randn(N, N, device="cuda")
B32 = torch.randn(N, N, device="cuda")   # stored as [N, K]: we compute A @ B.T


def make_cases():
    """Each case returns a function that runs ONE matmul. All preparation (casting,
    quantizing, rearranging scales) happens before timing, like loading weights once."""
    Bkn = B32.T.contiguous()  # [K, N] row-major: the fastest layout for plain FP32 matmul

    def fp32():
        torch.backends.cuda.matmul.allow_tf32 = False
        return lambda: A32 @ Bkn

    def tf32():
        torch.backends.cuda.matmul.allow_tf32 = True
        return lambda: A32 @ Bkn

    def half(dt):
        def f():
            a, b = A32.to(dt), Bkn.to(dt)
            return lambda: a @ b
        return f

    # scaled formats: tensor cores want A [M,K] row-major and B as [N,K] (".T" view)
    def fp8():
        (a, sa), (b, sb) = fp8_quantize(A32), fp8_quantize(B32)
        return lambda: torch._scaled_mm(a, b.T, sa, sb, out_dtype=torch.bfloat16)

    def mx(kind):
        def f():
            (a, sa), (b, sb) = mx_quantize(A32, kind), mx_quantize(B32, kind)
            sa, sb = to_blocked(sa), to_blocked(sb)
            return lambda: torch._scaled_mm(a, b.T, sa, sb, out_dtype=torch.bfloat16)
        return f

    def nvfp4():
        (a, sa, ga), (b, sb, gb) = nvfp4_quantize(A32), nvfp4_quantize(B32)
        sa, sb = to_blocked(sa), to_blocked(sb)
        # The global FP32 scale (ga*gb) is one number. Real kernels apply it inside the matmul
        # for free; here we apply it outside, only when checking accuracy (see below).
        fn = lambda: torch._scaled_mm(a, b.T, sa, sb, out_dtype=torch.bfloat16)
        fn.global_scale = (ga * gb).item()
        return fn

    return {"FP32": fp32, "TF32": tf32, "FP16": half(torch.float16), "BF16": half(torch.bfloat16),
            "FP8 e4m3": fp8, "MXFP8": mx("fp8"), "MXFP4": mx("fp4"), "NVFP4": nvfp4}


# accuracy reference: exact FP64 result on a 1024 x 1024 corner
ref = (A32[:1024].double() @ B32[:1024].double().T)
rows = []
for name, build in make_cases().items():
    try:
        fn = build()
        fn()
    except Exception as e:
        print(f"{name}: NOT SUPPORTED by PyTorch here -> {str(e).splitlines()[0][:100]}")
        continue
    with PowerSampler() as p:
        t, iters = time_for(fn, seconds=4)
    out = fn()[:1024, :1024].double() * getattr(fn, "global_scale", 1.0)
    rel_err = ((out - ref).norm() / ref.norm()).item()
    tflops = 2 * N**3 / t / 1e12
    rows.append({"format": name, "TFLOPS": tflops, "watts": p.avg_watts,
                 "TFLOPS/W": tflops / p.avg_watts, "error vs FP64": f"{rel_err * 100:.3f}%"})
    print(f"{name:9s} {tflops:7.1f} TFLOPS  {p.avg_watts:5.1f} W  err {rel_err*100:.3f}%")
torch.backends.cuda.matmul.allow_tf32 = False
base = rows[0]["TFLOPS"]
for r in rows:
    r["x vs FP32"] = r["TFLOPS"] / base
save_table(rows, HERE / "results" / "ladder", f"{N}x{N}x{N} matmul on GB10")

fig, ax = plt.subplots(figsize=(8, 4.5))
names = [r["format"] for r in rows]
bars = ax.bar(names, [r["TFLOPS"] for r in rows],
              color=[{"FP32": "#9aa5b1", "TF32": "#9aa5b1", "FP16": "#5b8fd6", "BF16": "#5b8fd6"}.get(n, "#e0a030" if "8" in n else "#c0504d") for n in names])
for b, r in zip(bars, rows):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['TFLOPS']:.0f}\n({r['x vs FP32']:.1f}x)",
            ha="center", va="bottom", fontsize=9)
ax.set_ylabel("TFLOPS (higher is better)")
ax.set_title("Same matmul, fewer bits: GB10 precision ladder")
ax.set_ylim(0, max(r["TFLOPS"] for r in rows) * 1.25)
fig.tight_layout()
fig.savefig(HERE / "results" / "ladder.png", dpi=120)
