"""Lesson 09: FP8 and block-scaled FP4 matmuls written in Triton.

The same 8192^3 matmul as lesson 04, but with our own kernels:
  BF16 (baseline)  -> tl.dot
  FP8 per-tensor   -> tl.dot on fp8 operands, scale applied once at the end
  FP8 per-row/col  -> same, with one scale per row of A and per column of B
  MXFP8 / MXFP4 / NVFP4 -> tl.dot_scaled (block scales applied inside the tensor core)
Each is checked against an exact FP64 result, timed, and compared with torch/cuBLAS.
Also saves the PTX of every kernel and reports which tensor-core instruction it uses."""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import triton
import triton.language as tl

from common.bench import save_table, time_cuda
from common.formats import fp8_quantize, mx_quantize, nvfp4_quantize, to_blocked

HERE = pathlib.Path(__file__).parent
torch.manual_seed(0)
N = 8192


# --------------------------------------------------------------------------------------
# Tile configs to try. Autotune times each one on the real shape and keeps the fastest.
# GB10 has ~100 KiB of shared memory per SM, which limits tile size x pipeline stages.
# --------------------------------------------------------------------------------------
def configs(bk_list):
    return [triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP": 8}, num_warps=w, num_stages=s)
            for bm, bn in [(128, 128), (128, 256)]
            for bk in bk_list
            for w in [4, 8]
            for s in [3, 4]]


@triton.jit
def tile_ids(M, N, BM: tl.constexpr, BN: tl.constexpr, GROUP: tl.constexpr):
    """Grouped ordering (lesson 08): neighbouring programs share rows of A, so A stays in L2."""
    pid = tl.program_id(0)
    n_m, n_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group = GROUP * n_n
    first_m = (pid // group) * GROUP
    size_m = min(n_m - first_m, GROUP)
    pm = first_m + (pid % group) % size_m
    pn = (pid % group) // size_m
    return pm, pn


# --- 1) BF16 baseline and FP8 with scales in the epilogue ------------------------------
# A is [M, K] row-major, B is [N, K] row-major (K-major, the "TN" layout of lesson 04).
@triton.autotune(configs(bk_list=[64, 128]), key=["M", "N", "K"])
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, sa_ptr, sb_ptr, M, N, K,
                  SCALE: tl.constexpr,  # 0 = none, 1 = per-tensor, 2 = per-row of A and per-column of B
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pm, pn = tile_ids(M, N, BM, BN, GROUP)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]          # [BM, BK]
    b_ptrs = b_ptr + rn[None, :] * K + rk[:, None]          # [BK, BN], read from [N, K]
    acc = tl.zeros((BM, BN), dtype=tl.float32)               # always accumulate in FP32 (-> 06.07)
    for _ in range(0, K, BK):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)  # fp8 x fp8 -> fp32 if inputs are fp8
        a_ptrs += BK
        b_ptrs += BK
    # Epilogue: undo the quantization scales once per output, not once per multiply.
    if SCALE == 1:
        acc = acc * (tl.load(sa_ptr) * tl.load(sb_ptr))
    if SCALE == 2:
        acc = acc * tl.load(sa_ptr + rm)[:, None] * tl.load(sb_ptr + rn)[None, :]
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))


# --- 2) Block-scaled formats with tl.dot_scaled -----------------------------------------
# A: [M, K/PACK] (FP4 = 2 values per byte, low nibble first), B: [N, K/PACK].
# Scales: plain row-major [M, K/G] and [N, K/G]. G = 32 (MX, E8M0 scales) or 16 (NVFP4, E4M3 scales).
SCALED_CONFIGS = [triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP": 8}, num_warps=w, num_stages=s)
                  for bm, bn, bk in [(128, 128, 128), (128, 256, 128), (128, 128, 256), (64, 128, 256), (128, 64, 256)]
                  for w in [4, 8]
                  for s in [2, 3]]


@triton.autotune(SCALED_CONFIGS, key=["M", "N", "K", "FMT", "G", "HINTS"])
@triton.jit
def block_scaled_kernel(a_ptr, b_ptr, c_ptr, sa_ptr, sb_ptr, M, N, K, global_scale,
                        FMT: tl.constexpr, PACK: tl.constexpr, G: tl.constexpr, HINTS: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pm, pn = tile_ids(M, N, BM, BN, GROUP)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK // PACK)          # bytes of K per tile
    rs = tl.arange(0, BK // G)             # scales of K per tile
    KB, KS = K // PACK, K // G             # row strides in bytes / in scales
    if HINTS:
        # Promise the compiler that each row's scales are contiguous and aligned. Without this it
        # loads them one byte at a time and can't put them in the async pipeline (see README).
        rs = tl.max_contiguous(tl.multiple_of(rs, BK // G), BK // G)
        KS = tl.multiple_of(KS, 16)
    a_ptrs = a_ptr + rm[:, None] * KB + rk[None, :]
    b_ptrs = b_ptr + rn[None, :] * KB + rk[:, None]
    sa_ptrs = sa_ptr + rm[:, None] * KS + rs[None, :]
    sb_ptrs = sb_ptr + rn[:, None] * KS + rs[None, :]   # [BN, BK/G]: NOT transposed (Triton's rule)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        acc = tl.dot_scaled(tl.load(a_ptrs), tl.load(sa_ptrs), FMT,
                            tl.load(b_ptrs), tl.load(sb_ptrs), FMT, acc)
        a_ptrs += BK // PACK
        b_ptrs += BK // PACK
        sa_ptrs += BK // G
        sb_ptrs += BK // G
    acc = acc * global_scale               # NVFP4's per-tensor FP32 scale (1.0 for MX formats)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))


def run_matmul(a, b, sa=None, sb=None, scale_mode=0):
    M, K = a.shape
    Nn = b.shape[0]
    c = torch.empty(M, Nn, device=a.device, dtype=torch.bfloat16)
    dummy = sa if sa is not None else c
    grid = lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(Nn, m["BN"]),)
    return matmul_kernel[grid](a, b, c, dummy, sb if sb is not None else c, M, Nn, K, SCALE=scale_mode), c


def run_block_scaled(a, b, sa, sb, fmt, pack, g, global_scale=1.0, hints=True):
    M, Nn, K = a.shape[0], b.shape[0], a.shape[1] * pack
    c = torch.empty(M, Nn, device=a.device, dtype=torch.bfloat16)
    grid = lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(Nn, m["BN"]),)
    return block_scaled_kernel[grid](a, b, c, sa, sb, M, Nn, K, global_scale,
                                     FMT=fmt, PACK=pack, G=g, HINTS=hints), c


# --------------------------------------------------------------------------------------
A32 = torch.randn(N, N, device="cuda")
B32 = torch.randn(N, N, device="cuda")      # [N, K]: we compute A @ B.T
ref = A32[:1024].double() @ B32[:1024].double().T


def rel_err(c, extra=1.0):
    out = c[:1024, :1024].double() * extra
    return ((out - ref).norm() / ref.norm()).item()


def mma_of(handle):
    """Which tensor-core instruction did the compiler emit?"""
    ptx = handle.asm["ptx"]
    found = sorted(set(re.findall(r"mma\.sync\.aligned\.[\w:.]+", ptx)))
    return found[0] if found else "none?", ptx


def tflops(t):
    return 2 * N**3 / t / 1e12


rows, evidence = [], []


def case(name, bits, triton_fn, torch_fn=None, err_scale=1.0, kernel=matmul_kernel):
    h, c = triton_fn()                                    # first call: autotune + compile
    err = rel_err(c, err_scale)
    t = time_cuda(lambda: triton_fn(), warmup=3, iters=20)
    instr, ptx = mma_of(h)
    # Keep the evidence small: the tensor-core instruction and how the kernel loads its scales.
    loads = sorted(set(re.findall(r"(cp\.async\.\w+\.shared\.global(?:\.L2::\w+)?|ld\.global(?:\.v\d)?\.b\d+)", ptx)))
    evidence.append(f"## {name}\n{instr}\nglobal loads used: {', '.join(loads)}\n")
    t_torch = "–"
    if torch_fn is not None:
        try:
            torch_fn()
            t_torch = tflops(time_cuda(torch_fn, warmup=3, iters=20))
        except Exception as e:
            t_torch = "refused: " + str(e).splitlines()[0][:60]
    print(f"{name:16s} Triton {tflops(t):6.1f} TFLOPS  torch {t_torch}  err {100*err:.2f}%  "
          f"best tile: {kernel.best_config}")
    print(f"{'':16s} {instr}")
    rows.append({"Format": name, "Bits/value": bits, "Triton TFLOPS": round(tflops(t), 1),
                 "torch/cuBLAS TFLOPS": t_torch if not isinstance(t_torch, float) else round(t_torch, 1),
                 "Error vs exact": f"{100*err:.2f}%",
                 "Tensor-core instruction": instr.replace("mma.sync.aligned.", "")})


# BF16 baseline
a16, b16 = A32.bfloat16(), B32.bfloat16()
case("BF16", "16", lambda: run_matmul(a16, b16), lambda: a16 @ b16.T)

# FP8 E4M3, one scale per tensor
(a8, sa8), (b8, sb8) = fp8_quantize(A32), fp8_quantize(B32)
sa8, sb8 = sa8.reshape(1).float(), sb8.reshape(1).float()
case("FP8 per-tensor", "8", lambda: run_matmul(a8, b8, sa8, sb8, 1),
     lambda: torch._scaled_mm(a8, b8.T, sa8.reshape(()), sb8.reshape(()), out_dtype=torch.bfloat16))

# FP8 E4M3, one scale per row of A and per column of B (one per output channel of the weight)
amax_r = A32.abs().amax(1, keepdim=True) / 448.0
amax_c = B32.abs().amax(1, keepdim=True) / 448.0
ar8, br8 = (A32 / amax_r).to(torch.float8_e4m3fn), (B32 / amax_c).to(torch.float8_e4m3fn)
sr, sc = amax_r.float().contiguous(), amax_c.float().contiguous()
case("FP8 per-row/col", "8", lambda: run_matmul(ar8, br8, sr.view(-1), sc.view(-1), 2),
     lambda: torch._scaled_mm(ar8, br8.T, sr, sc.view(1, -1), out_dtype=torch.bfloat16))

# MXFP8: E4M3 values, one E8M0 (power-of-two) scale per 32 values
(am, sam), (bm, sbm) = mx_quantize(A32, "fp8"), mx_quantize(B32, "fp8")
sam_u8, sbm_u8 = sam.view(torch.uint8), sbm.view(torch.uint8)   # Triton wants E8M0 as raw uint8
case("MXFP8", "8 + 8/32", lambda: run_block_scaled(am, bm, sam_u8, sbm_u8, "e4m3", 1, 32),
     lambda: torch._scaled_mm(am, bm.T, to_blocked(sam), to_blocked(sbm), out_dtype=torch.bfloat16), kernel=block_scaled_kernel)

# MXFP4: E2M1 values packed 2 per byte, one E8M0 scale per 32 values
(af, saf), (bf, sbf) = mx_quantize(A32, "fp4"), mx_quantize(B32, "fp4")
af_u8, bf_u8 = af.view(torch.uint8), bf.view(torch.uint8)
case("MXFP4", "4 + 8/32", lambda: run_block_scaled(af_u8, bf_u8, saf.view(torch.uint8), sbf.view(torch.uint8),
                                                   "e2m1", 2, 32),
     lambda: torch._scaled_mm(af, bf.T, to_blocked(saf), to_blocked(sbf), out_dtype=torch.bfloat16), kernel=block_scaled_kernel)

# NVFP4: E2M1 values, one E4M3 scale per 16 values, one FP32 scale per tensor
(an, san, gan), (bn, sbn, gbn) = nvfp4_quantize(A32), nvfp4_quantize(B32)
g = (gan * gbn).item()
an_u8, bn_u8 = an.view(torch.uint8), bn.view(torch.uint8)
case("NVFP4, no hints", "4 + 8/16", lambda: run_block_scaled(an_u8, bn_u8, san, sbn, "e2m1", 2, 16, g, hints=False),
     kernel=block_scaled_kernel)
case("NVFP4", "4 + 8/16", lambda: run_block_scaled(an_u8, bn_u8, san, sbn, "e2m1", 2, 16, g),
     lambda: torch._scaled_mm(an, bn.T, to_blocked(san), to_blocked(sbn), out_dtype=torch.bfloat16), kernel=block_scaled_kernel)

(HERE / "results" / "ptx_evidence.md").write_text(
    "# What the compiler emitted (from each kernel's PTX)\n\n" + "\n".join(evidence))
save_table(rows, HERE / "results" / "triton_fp8_fp4",
           title=f"{N}^3 matmul on {torch.cuda.get_device_name(0)}, Triton {triton.__version__}")

# chart: Triton vs torch/cuBLAS for each format
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

names = [r["Format"] for r in rows]
tri = [r["Triton TFLOPS"] for r in rows]
cub = [r["torch/cuBLAS TFLOPS"] if isinstance(r["torch/cuBLAS TFLOPS"], float) else 0 for r in rows]
x = range(len(names))
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar([i - 0.2 for i in x], tri, 0.4, label="our Triton kernel", color="#4C72B0")
ax.bar([i + 0.2 for i in x], cub, 0.4, label="torch / cuBLAS", color="#999999")
for i, r in enumerate(rows):
    if isinstance(r["torch/cuBLAS TFLOPS"], str) and r["torch/cuBLAS TFLOPS"].startswith("refused"):
        ax.text(i + 0.2, 8, "refused", rotation=90, ha="center", va="bottom", fontsize=8)
ax.set_xticks(list(x), names, rotation=20, ha="right")
ax.set_ylabel("TFLOPS (8192³)")
ax.set_title(f"Low-precision matmuls written in Triton, {torch.cuda.get_device_name(0)}")
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "results" / "triton_fp8_fp4.png", dpi=120)
