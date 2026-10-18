"""Lesson 16: why fewer bytes = faster tokens. One decode step of Qwen3-8B's linear layers
(36 layers x q,k,v,o,gate,up,down) with weights stored in BF16, FP8 and NVFP4, at batch 1-64.
Measured time per step vs the memory-bandwidth bound, plus weight-only W4A16 two ways."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import triton
import triton.language as tl

from common.bench import save_table, time_cuda
from common.formats import FP4_VALUES, nvfp4_quantize, to_blocked

HERE = pathlib.Path(__file__).parent
RES = HERE / "results"
torch.manual_seed(0)
dev = "cuda"

LAYERS = 36
HIDDEN, KV, INTER = 4096, 8 * 128, 12288
# (name, out_features N, in_features K) of the 7 linear layers in one Qwen3-8B block
SHAPES = [("q", HIDDEN, HIDDEN), ("k", KV, HIDDEN), ("v", KV, HIDDEN), ("o", HIDDEN, HIDDEN),
          ("gate", INTER, HIDDEN), ("up", INTER, HIDDEN), ("down", HIDDEN, INTER)]
BATCHES = [1, 4, 16, 64]
FP4_GPU = FP4_VALUES.to(dev)   # lookup table lives on the GPU (no CPU copies inside a CUDA graph)


# ---------------------------------------------------------------------------------------------
# Weights. Content doesn't matter for speed, so we fill them with random values/codes directly.
# ---------------------------------------------------------------------------------------------
def make_bf16():
    return [[torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02 for _, n, k in SHAPES] for _ in range(LAYERS)]


def make_fp8():
    return [[((torch.randn(n, k, device=dev) * 50).to(torch.float8_e4m3fn), torch.tensor(1e-3, device=dev))
             for _, n, k in SHAPES] for _ in range(LAYERS)]


def random_scales(n, k):
    return (torch.rand(n, k // 16, device=dev) * 0.5 + 0.5).to(torch.float8_e4m3fn)


def make_nvfp4():
    out = []
    for _ in range(LAYERS):
        layer = []
        for _, n, k in SHAPES:
            packed = torch.randint(0, 256, (n, k // 2), device=dev, dtype=torch.uint8)
            s = random_scales(n, k)
            layer.append((packed, s, to_blocked(s)))
        out.append(layer)
    return out


def nbytes(w):
    if isinstance(w, torch.Tensor):
        return w.numel() * w.element_size()
    return sum(nbytes(t) for t in w[:2])   # packed values + raw scales (not the padded copy)


# ---------------------------------------------------------------------------------------------
# Matmuls for each format. FP8/FP4 tensor-core GEMMs need M padded to a minimum (found below).
# ---------------------------------------------------------------------------------------------
def pad_rows(x, m):
    return x if x.shape[0] == m else torch.nn.functional.pad(x, (0, 0, 0, m - x.shape[0]))


def find_min_m(fn_for_m):
    for m in (1, 16, 32, 64, 128):
        try:
            fn_for_m(m)
            torch.cuda.synchronize()
            return m
        except Exception:
            continue
    raise RuntimeError("no working M")


def try_fp8(m):
    w = (torch.randn(256, 4096, device=dev)).to(torch.float8_e4m3fn)
    x = torch.randn(m, 4096, device=dev).to(torch.float8_e4m3fn)
    one = torch.tensor(1.0, device=dev)
    torch._scaled_mm(x, w.t(), one, one, out_dtype=torch.bfloat16)


def try_fp4(m):
    w = torch.randint(0, 256, (256, 2048), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    x = torch.randint(0, 256, (m, 2048), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    torch._scaled_mm(x, w.t(), to_blocked(random_scales(m, 4096)), to_blocked(random_scales(256, 4096)),
                     out_dtype=torch.bfloat16)


# ---------------------------------------------------------------------------------------------
# W4A16 the fused way: a Triton GEMV that reads the 4-bit weights and decodes them in registers.
# ---------------------------------------------------------------------------------------------
@triton.jit
def _fp4_decode(c):
    mag = c & 7
    e = mag >> 1
    m = (mag & 1).to(tl.float32)
    val = tl.where(e == 0, m * 0.5, (1.0 + m * 0.5) * (1 << e).to(tl.float32) * 0.5)
    return tl.where((c & 8) != 0, -val, val)


@triton.autotune(configs=[triton.Config({"BLOCK_N": bn, "BLOCK_KB": bk}, num_warps=w)
                          for bn in (4, 8, 16) for bk in (128, 256, 512) for w in (2, 4)],
                 key=["N", "KB"])
@triton.jit
def w4a16_gemv(Wp, S, XE, XO, Y, N, KB, gscale, BLOCK_N: tl.constexpr, BLOCK_KB: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for kb0 in range(0, KB, BLOCK_KB):
        kb = kb0 + tl.arange(0, BLOCK_KB)
        b = tl.load(Wp + n[:, None] * KB + kb[None, :]).to(tl.int32)        # 2 FP4 values per byte
        s = tl.load(S + n[:, None] * (KB // 8) + kb[None, :] // 8).to(tl.float32)   # 1 scale per 16 values
        xe = tl.load(XE + kb).to(tl.float32)                                # activations, even positions
        xo = tl.load(XO + kb).to(tl.float32)                                # odd positions
        w_lo, w_hi = _fp4_decode(b & 15), _fp4_decode(b >> 4)
        acc += tl.sum((w_lo * xe[None, :] + w_hi * xo[None, :]) * s, axis=1)
    tl.store(Y + n, (acc * gscale).to(tl.bfloat16))


def split_even_odd(x):
    return x[0::2].contiguous(), x[1::2].contiguous()


def gemv_w4a16(packed, scales, x, gscale=1.0):
    """x is either a vector or an already split (even, odd) pair."""
    n, kb = packed.shape
    y = torch.empty(n, device=dev, dtype=torch.bfloat16)
    xe, xo = x if isinstance(x, tuple) else split_even_odd(x)
    w4a16_gemv[lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)](packed, scales, xe, xo, y, n, kb, gscale)
    return y


def lut_dequant(packed, s):
    """The naive W4A16: decode the whole matrix to BF16 in memory, then a normal BF16 matmul."""
    n, kb = packed.shape
    vals = FP4_GPU
    codes = torch.stack([packed & 15, packed >> 4], -1).view(n, kb * 2).long()
    w = torch.where(codes >= 8, -vals[codes & 7], vals[codes & 7])
    return (w.view(n, -1, 16) * s.float().unsqueeze(-1)).view(n, kb * 2).to(torch.bfloat16)


def check_w4a16():
    """Fused kernel and naive path must agree with a real NVFP4 quantization."""
    W = torch.randn(4096, 4096, device=dev)
    packed, s, g = nvfp4_quantize(W)
    packed = packed.view(torch.uint8)
    x = torch.randn(4096, device=dev, dtype=torch.bfloat16)
    ref = (x.float() @ (lut_dequant(packed, s).float() * g).T)
    fused = gemv_w4a16(packed, s, x, g.item()).float()
    return ((fused - ref).norm() / ref.norm()).item()


# ---------------------------------------------------------------------------------------------
# One decode step = all 252 matmuls. Captured in a CUDA graph, like real engines do, so we time
# the GPU work and not Python's launch overhead.
# ---------------------------------------------------------------------------------------------
def step_fn(fmt, weights, m, m_pad):
    xs = {k: torch.randn(m, k, device=dev, dtype=torch.bfloat16) for k in (HIDDEN, INTER)}
    if fmt == "BF16":
        return lambda: [torch.nn.functional.linear(xs[w.shape[1]], w) for layer in weights for w in layer]
    if fmt == "FP8":
        xq = {k: pad_rows(v, m_pad).to(torch.float8_e4m3fn) for k, v in xs.items()}
        one = torch.tensor(1.0, device=dev)
        return lambda: [torch._scaled_mm(xq[w.shape[1]], w.t(), one, s, out_dtype=torch.bfloat16)
                        for layer in weights for w, s in layer]
    if fmt == "NVFP4":
        xq = {k: (torch.randint(0, 256, (m_pad, k // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
                  to_blocked(random_scales(m_pad, k))) for k in (HIDDEN, INTER)}
        def run():
            out = []
            for layer in weights:
                for p, s, sb in layer:
                    k = p.shape[1] * 2
                    xa, xs_ = xq[k]
                    out.append(torch._scaled_mm(xa, p.view(torch.float4_e2m1fn_x2).t(), xs_, sb, out_dtype=torch.bfloat16))
            return out
        return run
    if fmt == "W4A16 naive":
        return lambda: [torch.nn.functional.linear(xs[p.shape[1] * 2], lut_dequant(p, s))
                        for layer in weights for p, s, _ in layer]
    if fmt == "W4A16 fused":
        x1 = {k: split_even_odd(v[0]) for k, v in xs.items()}
        return lambda: [gemv_w4a16(p, s, x1[p.shape[1] * 2]) for layer in weights for p, s, _ in layer]
    raise ValueError(fmt)


def time_step(fn, graph=True):
    fn()   # warm up (and compile / autotune Triton)
    torch.cuda.synchronize()
    if not graph:
        return time_cuda(fn, warmup=2, iters=5)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return time_cuda(g.replay, warmup=3, iters=10)


def measure_read_bw():
    x = torch.empty(1 << 30, device=dev, dtype=torch.float32)   # 4 GiB
    x.uniform_()
    t = time_cuda(lambda: x.sum(), warmup=3, iters=10)
    bw = x.numel() * 4 / t / 1e9
    del x
    torch.cuda.empty_cache()
    return bw


def main():
    bw = measure_read_bw()
    print(f"measured read bandwidth: {bw:.0f} GB/s")
    m_fp8, m_fp4 = find_min_m(try_fp8), find_min_m(try_fp4)
    print(f"smallest M accepted by _scaled_mm: FP8 {m_fp8}, NVFP4 {m_fp4}")
    err = check_w4a16()
    print(f"fused W4A16 kernel vs dequantize+matmul: rel. diff {err:.2e}")

    rows, curves = [], {}
    bf16_ms = {}
    for fmt, make in (("BF16", make_bf16), ("FP8", make_fp8), ("NVFP4", make_nvfp4)):
        weights = make()
        gb = sum(nbytes(w) for layer in weights for w in layer) / 1e9
        for m in BATCHES:
            m_pad = m if fmt == "BF16" else max(m, m_fp8 if fmt == "FP8" else m_fp4)
            ms = time_step(step_fn(fmt, weights, m, m_pad)) * 1e3
            bound = gb / bw * 1e3
            if fmt == "BF16":
                bf16_ms[m] = ms
            rows.append({"format": fmt, "weights GB": gb, "batch M": m, "M sent to GPU": m_pad,
                         "ms / step": ms, "bound ms (bytes / BW)": bound, "% of bound": 100 * bound / ms,
                         "tokens/s (all users)": m / ms * 1e3, "speed-up vs BF16": bf16_ms[m] / ms})
            curves.setdefault(fmt, []).append((m, ms, bound))
            print(rows[-1])
        if fmt == "NVFP4":
            for wfmt in ("W4A16 naive", "W4A16 fused"):
                ms = time_step(step_fn(wfmt, weights, 1, 1)) * 1e3
                rows.append({"format": wfmt, "weights GB": gb, "batch M": 1, "M sent to GPU": 1,
                             "ms / step": ms, "bound ms (bytes / BW)": gb / bw * 1e3,
                             "% of bound": 100 * gb / bw * 1e3 / ms, "tokens/s (all users)": 1 / ms * 1e3,
                             "speed-up vs BF16": bf16_ms[1] / ms})
                print(rows[-1])
            # launch overhead: the same NVFP4 step without a CUDA graph
            eager = time_step(step_fn("NVFP4", weights, 1, m_fp4), graph=False) * 1e3
        del weights
        torch.cuda.empty_cache()

    save_table(rows, RES / "decode_step", f"Qwen3-8B linear layers, one decode step (read BW measured: {bw:.0f} GB/s)")
    save_table([{"measured read bandwidth GB/s": bw, "min M for FP8 _scaled_mm": m_fp8,
                 "min M for NVFP4 _scaled_mm": m_fp4, "fused W4A16 rel. diff": f"{err:.2e}",
                 "NVFP4 M=1 step without CUDA graph (ms)": eager}],
               RES / "setup", "Setup facts")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"BF16": "tab:blue", "FP8": "tab:orange", "NVFP4": "tab:green"}
    for fmt, pts in curves.items():
        ms_ = [p[0] for p in pts]
        ax.plot(ms_, [p[1] for p in pts], "o-", color=colors[fmt], label=f"{fmt} measured")
        ax.plot(ms_, [p[2] for p in pts], "--", color=colors[fmt], alpha=0.6, label=f"{fmt} bound (bytes / BW)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch M (tokens decoded at once)")
    ax.set_ylabel("ms per decode step (linear layers only)")
    ax.set_title("Qwen3-8B decode step on GB10: time follows bytes, not batch")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RES / "decode_step.png", dpi=120)


if __name__ == "__main__":
    main()
