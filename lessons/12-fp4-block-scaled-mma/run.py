"""Lesson 12: call the FP4 block-scaled tensor-core instruction (mma.sync ... kind::mxf4nvf4) by hand.

1. one instruction, one warp, checked against a reference (proves the register + scale layouts)
2. a tiled NVFP4 GEMM built on it, checked, and timed against cuBLAS (torch._scaled_mm)
3. the same kernel for MXFP4, the format PyTorch refuses on GB10
4. the SASS instruction the compiler emits
"""
import ctypes
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch

from common.bench import PowerSampler, save_table, time_cuda, time_for
from common.formats import fp4_decode, mx_quantize, nvfp4_quantize, to_blocked, unpack_fp4

HERE = pathlib.Path(__file__).parent
BUILD = HERE / "build"
RES = HERE / "results"
NVCC = "/usr/local/cuda/bin/nvcc"
# NOTE: plain "-arch=sm_121a" also emits generic sm_121 PTX, which ptxas rejects for this instruction.
ARCH = ["-gencode", "arch=compute_121a,code=sm_121a"]


def build() -> ctypes.CDLL:
    BUILD.mkdir(exist_ok=True)
    so = BUILD / "libfp4mma.so"
    src = HERE / "fp4_mma.cu"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        cmd = [NVCC, "-O3", *ARCH, "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)]
        print("building:", " ".join(cmd[1:]))
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.single_mma.argtypes = [ctypes.c_int] + [ctypes.c_uint64] * 5
    lib.gemm_fp4.argtypes = [ctypes.c_int] * 3 + [ctypes.c_uint64] * 5 + [ctypes.c_int] * 3 + [ctypes.c_float]
    return lib


def u8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def ptr(t: torch.Tensor) -> int:
    return t.data_ptr()


# ---- quantize helpers returning (packed bytes, scale bytes, dequantized-without-global, global) ----
def q_nvfp4(x):
    packed, sf, g = nvfp4_quantize(x)
    vals = fp4_decode(unpack_fp4(packed))                      # FP4 values, no scale
    deq = (vals.view(x.shape[0], -1, 16) * sf.float().unsqueeze(-1)).view_as(x)
    return u8(packed), u8(sf), deq, g.item()


def q_mxfp4(x):
    packed, sf = mx_quantize(x, "fp4")
    vals = fp4_decode(unpack_fp4(packed))
    deq = (vals.view(x.shape[0], -1, 32) * sf.float().unsqueeze(-1)).view_as(x)
    return u8(packed), u8(sf), deq, 1.0


QUANT = {16: ("NVFP4", q_nvfp4), 32: ("MXFP4", q_mxfp4)}


def test_single(lib):
    rows = []
    for sfv, (name, q) in QUANT.items():
        torch.manual_seed(1)
        A, B = torch.randn(16, 64, device="cuda"), torch.randn(8, 64, device="cuda")
        a, sa, da, _ = q(A)
        b, sb, db, _ = q(B)
        D = torch.zeros(16, 8, device="cuda")
        assert lib.single_mma(sfv, ptr(a), ptr(b), ptr(sa), ptr(sb), ptr(D)) == 0
        torch.cuda.synchronize()
        ref = (da.double() @ db.double().T)
        diff = (D.double() - ref).abs().max().item()
        rows.append({"format": name, "instruction": f"m16n8k64 kind::mxf4nvf4 scale_vec::{64 // sfv}X",
                     "max |hw - reference|": "0 (exact)" if diff == 0 else f"{diff:.2e} abs",
                     "max |reference|": f"{ref.abs().max().item():.3g} abs"})
    return rows


VERSIONS = {1: "v1 plain loads", 2: "v2 + ldmatrix", 3: "v3 + block swizzle"}


def run_gemm(lib, sfv, version, stages, a, b, sa, sb, C, M, N, K, alpha):
    err = lib.gemm_fp4(sfv, version, stages, ptr(a), ptr(b), ptr(sa), ptr(sb), ptr(C), M, N, K, alpha)
    if err != 0:
        raise RuntimeError(f"gemm_fp4 returned {err}")


def test_gemm(lib):
    rows = []
    M = N = K = 2048
    torch.manual_seed(2)
    A, B = torch.randn(M, K, device="cuda"), torch.randn(N, K, device="cuda")
    for sfv, (name, q) in QUANT.items():
        a, sa, da, ga = q(A)
        b, sb, db, gb = q(B)
        ref = (da @ db.T) * (ga * gb)                        # FP32 matmul of the dequantized values
        for version, vname in VERSIONS.items():
            for stages in (2, 3, 4):
                C = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
                run_gemm(lib, sfv, version, stages, a, b, sa, sb, C, M, N, K, ga * gb)
                torch.cuda.synchronize()
                rel = ((C.float() - ref).norm() / ref.norm()).item()
                rows.append({"format": name, "kernel": vname, "stages": stages, "size": f"{M}³",
                             "rel. error vs FP32 reference": f"{100 * rel:.3f} %"})
    return rows


def bench(lib):
    rows = []
    for n in (4096, 8192):
        torch.manual_seed(3)
        A, B = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
        flops = 2 * n**3
        nv_a, nv_b = nvfp4_quantize(A), nvfp4_quantize(B)
        ga, gb = nv_a[2].item(), nv_b[2].item()
        # cuBLAS NVFP4 via PyTorch
        sa_bl, sb_bl = to_blocked(nv_a[1]), to_blocked(nv_b[1])
        cublas = lambda: torch._scaled_mm(nv_a[0], nv_b[0].T, sa_bl, sb_bl, out_dtype=torch.bfloat16)
        t = time_cuda(cublas, warmup=10, iters=30)
        rows.append({"size": f"{n}³", "kernel": "cuBLAS NVFP4 (torch._scaled_mm)", "TFLOPS": flops / t / 1e12})
        # ours
        for sfv, (name, q) in QUANT.items():
            a, sa, _, ga_ = q(A)
            b, sb, _, gb_ = q(B)
            C = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)
            for version, vname in VERSIONS.items():
                if sfv == 32 and version != 3:
                    continue                      # MXFP4: only the final version
                best = None
                for stages in (2, 3, 4):
                    fn = lambda s=stages, v=version: run_gemm(lib, sfv, v, s, a, b, sa, sb, C, n, n, n, ga_ * gb_)
                    t = time_cuda(fn, warmup=5, iters=20)
                    if best is None or t < best[0]:
                        best = (t, stages)
                rows.append({"size": f"{n}³", "kernel": f"ours {name} {vname} ({best[1]} stages)",
                             "TFLOPS": flops / best[0] / 1e12})
        # PyTorch MXFP4 (expected to be refused on GB10)
        try:
            ma, mb = mx_quantize(A, "fp4"), mx_quantize(B, "fp4")
            fn = lambda: torch._scaled_mm(ma[0], mb[0].T, to_blocked(ma[1]), to_blocked(mb[1]), out_dtype=torch.bfloat16)
            t = time_cuda(fn, warmup=5, iters=20)
            rows.append({"size": f"{n}³", "kernel": "cuBLAS MXFP4 (torch._scaled_mm)", "TFLOPS": flops / t / 1e12})
        except Exception as e:
            msg = str(e).splitlines()[0][:70]
            rows.append({"size": f"{n}³", "kernel": f"cuBLAS MXFP4: refused ('{msg}')", "TFLOPS": float("nan")})
    return rows


BEST_STAGES = 3


def power(lib):
    """Watts and clock while each kernel runs for a few seconds (8192³)."""
    n = 8192
    torch.manual_seed(3)
    A, B = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
    nv_a, nv_b = nvfp4_quantize(A), nvfp4_quantize(B)
    sa_bl, sb_bl = to_blocked(nv_a[1]), to_blocked(nv_b[1])
    a, sa, _, ga = q_nvfp4(A)
    b, sb, _, gb = q_nvfp4(B)
    C = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)
    cases = {
        "cuBLAS NVFP4": lambda: torch._scaled_mm(nv_a[0], nv_b[0].T, sa_bl, sb_bl, out_dtype=torch.bfloat16),
        "ours NVFP4 v3": lambda: run_gemm(lib, 16, 3, BEST_STAGES, a, b, sa, sb, C, n, n, n, ga * gb),
    }
    rows = []
    for name, fn in cases.items():
        with PowerSampler() as p:
            t, _ = time_for(fn, seconds=4)
        rows.append({"kernel": name, "TFLOPS": 2 * n**3 / t / 1e12, "watts": p.avg_watts})
    return rows


def sass():
    out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", str(BUILD / "libfp4mma.so")],
                         capture_output=True, text=True).stdout
    lines = [l.strip() for l in out.splitlines() if "MMA" in l]
    picks, seen = [], set()
    for l in lines:
        op = l.split()[1] if l.startswith("/*") else l.split()[0]
        if op not in seen:
            seen.add(op)
            picks.append(" ".join(l.split("/*")[1].split("*/")[1].split()) if "*/" in l else l)
    return picks, len(lines)


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    lib = build()
    print(f"GPU: {torch.cuda.get_device_name(0)}  (sm_{''.join(map(str, torch.cuda.get_device_capability()))})")
    save_table(test_single(lib), RES / "single_mma", "1. One instruction, one warp: hardware vs reference")
    save_table(test_gemm(lib), RES / "gemm_check", "2. Tiled GEMM correctness (output in BF16)")
    save_table(bench(lib), RES / "speed", "3. Speed: our kernel vs cuBLAS")
    save_table(power(lib), RES / "power", "4. Power at 8192³")
    picks, total = sass()
    txt = "### 5. SASS: the instruction the GPU actually runs\n\n```\n" + "\n".join(picks) + "\n```\n" \
          + f"\n{total} MMA instructions in the library in total.\n"
    (RES / "sass.md").write_text(txt)
    print("\n" + txt)
