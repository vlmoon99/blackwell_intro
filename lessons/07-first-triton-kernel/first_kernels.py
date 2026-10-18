"""Lesson 07: first Triton kernels on GB10.

1. vector add            (program_id, arange, masks, grid)
2. fused SiLU(x) * y     (one kernel instead of two: fewer trips to memory)
3. row softmax           (one row per program, safe-softmax trick from 06.07)

Each kernel is checked against PyTorch, then timed across sizes. We report effective
bandwidth (useful bytes / time) and compare it with lesson 02's memory bandwidth.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from common.bench import save_table, time_cuda

HERE = pathlib.Path(__file__).parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
torch.manual_seed(0)


# ---------------------------------------------------------------- 1. vector add
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                     # which block am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)   # the BLOCK element indices I own
    mask = offs < n                            # the last block may run past the end
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def add(x, y, BLOCK=1024):
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK),)            # one program per block
    add_kernel[grid](x, y, out, n, BLOCK=BLOCK)
    return out


# ---------------------------------------------------------------- 2. fused SiLU(x) * y
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (512, 1024, 2048, 4096, 8192)
        for w in (4, 8)
    ],
    key=["n"],                                 # re-tune when the size changes
)
@triton.jit
def silu_mul_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)   # maths in FP32,
    y = tl.load(y_ptr + offs, mask=mask).to(tl.float32)
    out = x * tl.sigmoid(x) * y
    tl.store(out_ptr + offs, out.to(tl.bfloat16), mask=mask)  # storage in BF16


def silu_mul(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    silu_mul_kernel[grid](x, y, out, n)
    return out


def silu_mul_eager(x, y):
    return F.silu(x) * y                       # 2 kernels: silu writes a temp, mul reads it back


# ---------------------------------------------------------------- 3. row softmax
@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)                     # one program = one row
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                  # safe softmax: exp never overflows (06.07)
    e = tl.exp(x)
    tl.store(out_ptr + row * stride + cols, e / tl.sum(e, axis=0), mask=mask)


def softmax(x):
    rows, cols = x.shape
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(cols)       # the whole row fits in one block
    num_warps = 4 if BLOCK <= 2048 else 8 if BLOCK <= 8192 else 16
    softmax_kernel[(rows,)](x, out, cols, x.stride(0), BLOCK=BLOCK, num_warps=num_warps)
    return out


# ---------------------------------------------------------------- helpers
def rel_err(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


def gbps(nbytes, sec):
    return nbytes / sec / 1e9


def timed(fn, nbytes):
    iters = 200 if nbytes < 64e6 else 30
    return gbps(nbytes, time_cuda(fn, warmup=5, iters=iters))


try:
    silu_mul_compiled = torch.compile(silu_mul_eager)
    softmax_compiled = torch.compile(lambda x: torch.softmax(x, dim=-1))
    _x = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    silu_mul_compiled(_x, _x)
    softmax_compiled(torch.randn(8, 1024, device="cuda"))
    HAVE_COMPILE = True
except Exception as e:  # torch.compile needs a working Triton + C compiler
    print("torch.compile unavailable:", type(e).__name__, str(e)[:100])
    HAVE_COMPILE = False


def main():
    print(torch.cuda.get_device_name(0), "| Triton", triton.__version__)

    # ---- correctness first
    x = torch.randn(1_000_003, device="cuda")      # odd size: tests the mask
    y = torch.randn_like(x)
    e_add = rel_err(add(x, y), x + y)
    xb, yb = x.bfloat16(), y.bfloat16()
    e_silu = rel_err(silu_mul(xb, yb), (F.silu(xb.float()) * yb.float()))
    s = torch.randn(1000, 3000, device="cuda")
    e_sm = rel_err(softmax(s), torch.softmax(s, dim=-1))
    big = torch.full((4, 1024), 1e4, device="cuda")  # naive exp(1e4) = inf; safe version is fine
    e_big = rel_err(softmax(big), torch.softmax(big, dim=-1))
    check = [
        {"kernel": "vector add (FP32, n=1,000,003)", "max rel error": f"{e_add:.1e} ok"},
        {"kernel": "SiLU(x)*y (BF16)", "max rel error": f"{e_silu:.1e} ok"},
        {"kernel": "softmax 1000x3000 (FP32)", "max rel error": f"{e_sm:.1e} ok"},
        {"kernel": "softmax of 1e4 (overflow test)", "max rel error": f"{e_big:.1e} ok"},
    ]
    save_table(check, RES / "correctness", "Correctness vs PyTorch")
    assert max(e_add, e_silu, e_sm, e_big) < 1e-2

    # ---- 1 + 2: elementwise sweep
    rows, curves = [], {}
    for p in range(12, 29, 2):
        n = 2**p
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        ab, bb = a.bfloat16(), b.bfloat16()
        add_bytes = 3 * n * 4                  # read x, read y, write out (FP32)
        silu_bytes = 3 * n * 2                 # same, BF16: the *useful* traffic
        r = {
            "elements": f"2^{p}",
            "MB moved": add_bytes / 1e6,
            "add Triton GB/s": timed(lambda: add(a, b), add_bytes),
            "add torch GB/s": timed(lambda: a + b, add_bytes),
            "SiLU*y fused Triton GB/s": timed(lambda: silu_mul(ab, bb), silu_bytes),
            "SiLU*y eager torch GB/s": timed(lambda: silu_mul_eager(ab, bb), silu_bytes),
        }
        if HAVE_COMPILE:
            r["SiLU*y torch.compile GB/s"] = timed(lambda: silu_mul_compiled(ab, bb), silu_bytes)
        rows.append(r)
        for k, v in r.items():
            if k.endswith("GB/s"):
                curves.setdefault(k, []).append((n, v))
    save_table(rows, RES / "elementwise", "Elementwise kernels: effective GB/s (useful bytes / time)")

    best = silu_mul_kernel.best_config
    print(f"\nautotune picked for the last size: {best}")

    # ---- 3: softmax sweep (4096 rows, growing row length)
    srows = []
    for cols in (256, 1024, 4096, 16384):
        xs = torch.randn(4096, cols, device="cuda")
        nb = 2 * xs.numel() * 4
        r = {
            "shape": f"4096 x {cols}",
            "Triton GB/s": timed(lambda: softmax(xs), nb),
            "torch.softmax GB/s": timed(lambda: torch.softmax(xs, dim=-1), nb),
        }
        if HAVE_COMPILE:
            r["torch.compile GB/s"] = timed(lambda: softmax_compiled(xs), nb)
        srows.append(r)
    save_table(srows, RES / "softmax", "Row softmax (FP32): effective GB/s")

    # ---- look inside: what did Triton generate?
    xa = torch.randn(4096, device="cuda")
    out = torch.empty_like(xa)
    k = add_kernel[(4,)](xa, xa, out, 4096, BLOCK=1024)
    (RES / "add_kernel.ptx").write_text(k.asm["ptx"].replace(str(ROOT), "."))
    (RES / "add_kernel.ttgir").write_text(k.asm["ttgir"].replace(str(ROOT), "."))
    ptx = k.asm["ptx"]
    info = [{
        "registers per thread": k.n_regs,
        "spilled registers": k.n_spills,
        "PTX target": next(l.split()[-1] for l in ptx.splitlines() if l.startswith(".target")),
        "vector loads (ld.global.v4)": ptx.count("ld.global.v4"),
        "PTX lines": len(ptx.splitlines()),
    }]
    save_table(info, RES / "add_kernel_info", "What Triton generated for add_kernel (BLOCK=1024, 4 warps)")

    # ---- chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k_, pts in curves.items():
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=k_.replace(" GB/s", ""))
    ax.axhline(265, color="gray", ls="--", lw=1)
    ax.text(2**12, 270, "lesson 02 read bandwidth (~265 GB/s)", color="gray", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("elements")
    ax.set_ylabel("effective GB/s")
    ax.set_title("GB10: elementwise kernels, Triton vs PyTorch")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "elementwise.png", dpi=120)
    print("\nsaved", RES / "elementwise.png")


if __name__ == "__main__":
    main()
