"""Lesson 08: tiled matmul in Triton vs cuBLAS on GB10.

Step by step, at 2048^3 BF16:
  1. naive          one output per program, CUDA cores          (memory-bound)
  2. register tile  32x32 outputs per program, CUDA cores       (data reuse)
  3. tl.dot tile    128x128 tile, K loop, tensor cores          (the real thing)
  4. + grouped program order for L2 reuse
  5. + autotuning (block sizes, num_warps, num_stages)
Then: the autotuned kernel vs torch.matmul (cuBLAS) on square and LLM shapes,
a fused bias+SiLU epilogue, and what tl.dot compiles to on sm_121.
"""
import pathlib
import re
import subprocess
import sys
import tempfile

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
DT = torch.bfloat16


# ------------------------------------------------------------- 1. naive: one output per program
@triton.jit
def naive_kernel(a, b, c, M, N, K, sam, sak, sbk, sbn, scm, scn, BK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    acc = tl.zeros((BK,), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(a + i * sam + ks * sak, mask=ks < K, other=0.0)   # a row piece
        y = tl.load(b + ks * sbk + j * sbn, mask=ks < K, other=0.0)   # a column piece
        acc += x.to(tl.float32) * y.to(tl.float32)
    tl.store(c + i * scm + j * scn, tl.sum(acc).to(tl.bfloat16))


# ------------------------------------------------------------- 2. register tile on CUDA cores
@triton.jit
def regtile_kernel(a, b, c, M, N, K, sam, sak, sbk, sbn, scm, scn,
                   BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K):                         # outer product per k: each loaded
        x = tl.load(a + rm * sam + k * sak, mask=rm < M, other=0.0).to(tl.float32)   # value
        y = tl.load(b + k * sbk + rn * sbn, mask=rn < N, other=0.0).to(tl.float32)   # is used
        acc += x[:, None] * y[None, :]                                               # BN / BM times
    tl.store(c + rm[:, None] * scm + rn[None, :] * scn, acc.to(tl.bfloat16),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


# ------------------------------------------------------------- 3-5. tensor-core tiles
@triton.jit
def tile_body(a, b, M, N, K, sam, sak, sbk, sbn, pid_m, pid_n,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = a + rm[:, None] * sam + rk[None, :] * sak     # [BM, BK] tile of A
    b_ptrs = b + rk[:, None] * sbk + rn[None, :] * sbn     # [BK, BN] tile of B
    acc = tl.zeros((BM, BN), dtype=tl.float32)             # FP32 accumulator (06.07)
    for k in range(0, tl.cdiv(K, BK)):
        kmask = rk < K - k * BK
        x = tl.load(a_ptrs, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        y = tl.load(b_ptrs, mask=kmask[:, None] & (rn[None, :] < N), other=0.0)
        acc = tl.dot(x, y, acc)                            # tensor cores
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    return acc, rm, rn


@triton.jit
def matmul_kernel(a, b, c, bias, M, N, K, sam, sak, sbk, sbn, scm, scn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  GROUP_M: tl.constexpr, EPILOGUE: tl.constexpr):
    pid = tl.program_id(0)
    n_m = tl.cdiv(M, BM)
    n_n = tl.cdiv(N, BN)
    if GROUP_M == 1:                       # plain row-major order of output tiles
        pid_m = pid // n_n
        pid_n = pid % n_n
    else:                                  # grouped order: GROUP_M rows of tiles walk
        per_group = GROUP_M * n_n          # down together, so their B columns stay in L2
        group = pid // per_group
        first_m = group * GROUP_M
        size_m = min(n_m - first_m, GROUP_M)
        pid_m = first_m + (pid % per_group) % size_m
        pid_n = (pid % per_group) // size_m
    acc, rm, rn = tile_body(a, b, M, N, K, sam, sak, sbk, sbn, pid_m, pid_n, BM, BN, BK)
    if EPILOGUE:                           # fused bias + SiLU, done in registers for free
        acc += tl.load(bias + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        acc = acc * tl.sigmoid(acc)
    tl.store(c + rm[:, None] * scm + rn[None, :] * scn, acc.to(tl.bfloat16),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def _cfg(bm, bn, bk, w, s, g=8):
    return triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP_M": g}, num_warps=w, num_stages=s)


CONFIGS = [
    _cfg(128, 128, 64, 4, 3), _cfg(128, 128, 64, 8, 3), _cfg(128, 256, 64, 8, 3),
    _cfg(256, 128, 64, 8, 3), _cfg(128, 128, 32, 4, 4), _cfg(64, 128, 64, 4, 4),
    _cfg(128, 64, 64, 4, 4), _cfg(64, 64, 64, 4, 5),
    # small-M configs for decode-like shapes (tl.dot needs tiles of at least 16)
    _cfg(16, 128, 128, 4, 4), _cfg(16, 64, 256, 4, 4), _cfg(32, 128, 128, 4, 4), _cfg(16, 256, 64, 4, 3),
]
matmul_tuned = triton.autotune(configs=CONFIGS, key=["M", "N", "K"])(matmul_kernel)


def run(kernel, a, b, bias=None, epilogue=False, **meta):
    M, K = a.shape
    _, N = b.shape
    c = torch.empty(M, N, device=a.device, dtype=DT)
    args = (a, b, c, bias if bias is not None else c, M, N, K,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1))
    if kernel is matmul_tuned:
        grid = lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(N, m["BN"]),)
        handle = kernel[grid](*args, EPILOGUE=epilogue)
    else:
        grid = (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
        handle = kernel[grid](*args, EPILOGUE=epilogue, **meta)
    return c, handle


def naive(a, b):
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty(M, N, device=a.device, dtype=DT)
    naive_kernel[(M, N)](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                         c.stride(0), c.stride(1), BK=128)
    return c


def regtile(a, b, BM=32, BN=32):
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty(M, N, device=a.device, dtype=DT)
    regtile_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
        c.stride(0), c.stride(1), BM=BM, BN=BN)
    return c


def rel_err(x, ref):
    return ((x.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


def tflops(M, N, K, sec):
    return 2 * M * N * K / sec / 1e12


def bench(fn, M, N, K):
    flops = 2 * M * N * K
    iters = max(3, min(50, int(2e12 / flops)))    # ~enough work to time well
    return tflops(M, N, K, time_cuda(fn, warmup=3, iters=iters))


def tile_ai(bm, bn, bk, nbytes=2):
    """FLOPs per byte loaded for one K-step of an output tile (06.10)."""
    return 2 * bm * bn * bk / ((bm * bk + bk * bn) * nbytes)


def main():
    print(torch.cuda.get_device_name(0), "| Triton", triton.__version__)

    # ---------------- the build-up at 2048^3
    S = 2048
    a = torch.randn(S, S, device="cuda", dtype=DT)
    b = torch.randn(S, S, device="cuda", dtype=DT)
    ref = a @ b
    fixed = dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3)
    steps = [
        ("1 naive: 1 output/program, CUDA cores", lambda: naive(a, b), "~0.5"),
        ("2 register tile 32x32, CUDA cores", lambda: regtile(a, b), f"{2*32*32/((32+32)*2):.0f}"),
        ("3 tl.dot tile 128x128x64, row order", lambda: run(matmul_kernel, a, b, GROUP_M=1, **fixed)[0],
         f"{tile_ai(128,128,64):.0f}"),
        ("4 + grouped order (GROUP_M=8)", lambda: run(matmul_kernel, a, b, GROUP_M=8, **fixed)[0],
         f"{tile_ai(128,128,64):.0f}"),
        ("5 + autotuned", lambda: run(matmul_tuned, a, b)[0], "-"),
        ("cuBLAS (torch.matmul)", lambda: a @ b, "-"),
    ]
    rows = []
    for name, fn, ai in steps:
        err = rel_err(fn(), ref)
        assert err < 2e-2, (name, err)
        rows.append({"step": name, "tile AI (FLOP/byte)": ai,
                     "TFLOPS": bench(fn, S, S, S), "max rel err": f"{err:.1e} ok"})
        print(f"  {name:42s} {rows[-1]['TFLOPS']:.2f} TFLOPS")
    save_table(rows, RES / "buildup", f"Build-up at {S}^3 BF16")
    tuned_2048 = str(matmul_tuned.best_config)

    # ---------------- grouped vs row order at a bigger size (L2 matters more)
    S2 = 8192
    a8 = torch.randn(S2, S2, device="cuda", dtype=DT)
    b8 = torch.randn(S2, S2, device="cuda", dtype=DT)
    grp = [{"order": name, "TFLOPS @ 8192^3": bench(
        lambda g=g: run(matmul_kernel, a8, b8, GROUP_M=g, **fixed)[0], S2, S2, S2)}
        for name, g in (("row-major (GROUP_M=1)", 1), ("grouped (GROUP_M=8)", 8))]
    save_table(grp, RES / "grouping", "Program order: row-major vs grouped, 128x128x64 tiles")
    del a8, b8

    # ---------------- Triton (autotuned) vs cuBLAS
    shapes = [(s, s, s, "square") for s in (512, 1024, 2048, 4096, 8192)] + [
        (m, 12288, 4096, "LLM up-proj") for m in (1, 16, 128, 4096)]
    vs = []
    for M, N, K, kind in shapes:
        x = torch.randn(M, K, device="cuda", dtype=DT)
        w = torch.randn(K, N, device="cuda", dtype=DT)
        r = x @ w
        err = rel_err(run(matmul_tuned, x, w)[0], r)
        assert err < 2e-2, (M, N, K, err)
        t_tri = bench(lambda: run(matmul_tuned, x, w)[0], M, N, K)
        t_cub = bench(lambda: x @ w, M, N, K)
        cfg = matmul_tuned.best_config
        vs.append({
            "shape (MxNxK)": f"{M}x{N}x{K}", "kind": kind,
            "Triton TFLOPS": t_tri, "cuBLAS TFLOPS": t_cub,
            "Triton % of cuBLAS": 100 * t_tri / t_cub,
            "picked tile (BMxBNxBK, warps, stages)":
                f"{cfg.kwargs['BM']}x{cfg.kwargs['BN']}x{cfg.kwargs['BK']}, {cfg.num_warps}, {cfg.num_stages}",
        })
        print(f"  {M}x{N}x{K}: Triton {t_tri:.1f}  cuBLAS {t_cub:.1f}")
    save_table(vs, RES / "vs_cublas", "Autotuned Triton vs cuBLAS, BF16 in, FP32 accumulate, BF16 out")

    # ---------------- fused epilogue: bias + SiLU
    ep = []
    for M in (128, 4096):
        N, K = 12288, 4096
        x = torch.randn(M, K, device="cuda", dtype=DT)
        w = torch.randn(K, N, device="cuda", dtype=DT)
        bias = torch.randn(N, device="cuda", dtype=DT)
        r = F.silu((x.float() @ w.float()) + bias.float())
        err = rel_err(run(matmul_tuned, x, w, bias=bias, epilogue=True)[0], r)
        assert err < 2e-2, err
        ep.append({
            "M": M,
            "torch: silu(x@w + bias), 3 kernels": bench(lambda: F.silu(x @ w + bias), M, N, K),
            "torch: silu(addmm), 2 kernels": bench(lambda: F.silu(torch.addmm(bias, x, w)), M, N, K),
            "Triton fused epilogue, 1 kernel": bench(
                lambda: run(matmul_tuned, x, w, bias=bias, epilogue=True)[0], M, N, K),
        })
    save_table(ep, RES / "epilogue", "Fused bias + SiLU epilogue, N=12288 K=4096, TFLOPS (incl. epilogue)")

    # ---------------- what does tl.dot become on sm_121?
    _, h = run(matmul_kernel, a, b, GROUP_M=8, **fixed)
    ptx = h.asm["ptx"]
    mma_ptx = sorted(set(re.findall(r"(mma\.sync\.aligned\.[\w.]+|wgmma[\w.]*|tcgen05[\w.]*)", ptx)))
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(h.asm["cubin"])
        f.flush()
        sass = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", f.name],
                              capture_output=True, text=True).stdout
    hmma = re.findall(r"\b(HMMA\.[\w.]+)", sass)
    ldsm = re.findall(r"\b(LDSM\.[\w.]+)", sass)
    async_cp = re.findall(r"\b(LDGSTS[\w.]*)", sass)
    (RES / "matmul_128x128x64.ptx").write_text(ptx.replace(str(ROOT), "."))
    (RES / "matmul_128x128x64.sass").write_text(sass.replace(str(ROOT), "."))
    inside = [{
        "PTX target": next(l.split()[-1] for l in ptx.splitlines() if l.startswith(".target")),
        "PTX tensor-core instr": ", ".join(mma_ptx) or "none",
        "SASS HMMA count / kinds": f"{len(hmma)} / {', '.join(sorted(set(hmma)))}",
        "LDSM (smem->reg)": len(ldsm),
        "LDGSTS (async copy)": len(async_cp),
        "registers": h.n_regs, "spills": h.n_spills,
        "shared mem (KB)": round(h.metadata.shared / 1024, 1),
    }]
    save_table(inside, RES / "inside", "What tl.dot compiles to (128x128x64, 4 warps, 3 stages)")

    # ---------------- chart
    sq = [r for r in vs if r["kind"] == "square"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = [int(r["shape (MxNxK)"].split("x")[0]) for r in sq]
    ax.plot(xs, [r["cuBLAS TFLOPS"] for r in sq], marker="o", label="cuBLAS (torch.matmul)")
    ax.plot(xs, [r["Triton TFLOPS"] for r in sq], marker="s", label="Triton, autotuned")
    for r in rows[:2]:
        ax.axhline(r["TFLOPS"], ls=":", lw=1, color="gray")
        ax.text(xs[0], r["TFLOPS"] * 1.15, r["step"][2:] + " @2048", fontsize=7, color="gray")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("N (square N x N x N, BF16)")
    ax.set_ylabel("TFLOPS")
    ax.set_title("GB10: Triton tiled matmul vs cuBLAS")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RES / "vs_cublas.png", dpi=120)
    print("\nautotune pick at 2048^3:", tuned_2048)


if __name__ == "__main__":
    main()
