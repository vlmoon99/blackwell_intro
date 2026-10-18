"""Lesson 15: number formats by hand. INT8, FP8 (E4M3/E5M2), MXFP4 and NVFP4 built bit by bit
in plain PyTorch, checked against PyTorch's own casts and against the FP4 tensor cores, then
applied to real Qwen3-8B weights."""
import glob
import json
import math
import os
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common.bench import save_table
from common.formats import nvfp4_quantize as ref_nvfp4_quantize
from common.formats import to_blocked

HERE = pathlib.Path(__file__).parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
torch.manual_seed(0)
dev = "cuda"

# ---------------------------------------------------------------------------------------------
# 1. One generic "round to a small float" routine. Every float format is just
#    (exponent bits, mantissa bits, bias, largest value). (→ 06.07)
# ---------------------------------------------------------------------------------------------
FORMATS = {
    #           exp man bias  max      has_inf
    "E4M3": dict(e=4, m=3, bias=7, max=448.0),      # FP8 for weights/activations
    "E5M2": dict(e=5, m=2, bias=15, max=57344.0),   # FP8 for gradients (more range)
    "E2M1": dict(e=2, m=1, bias=1, max=6.0),        # FP4
}


def exponent(a: torch.Tensor) -> torch.Tensor:
    """floor(log2(a)) computed exactly: frexp splits a = mantissa * 2^exp with mantissa in [0.5, 1)."""
    return (torch.frexp(a)[1] - 1).float()


def round_to_float(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Round to the nearest value of a small float format (round half to even, saturate)."""
    f = FORMATS[fmt]
    x = x.float()
    a = x.abs().clamp(max=f["max"])
    min_exp = 1 - f["bias"]                                  # smallest normal exponent
    e = exponent(a).clamp(min=min_exp)                       # below: subnormals share min_exp
    step = torch.exp2(e - f["m"])                             # distance between neighbours (1 ulp)
    q = torch.round(a / step) * step                          # torch.round = round half to even
    return torch.sign(x) * q.clamp(max=f["max"])


def encode_float(v: torch.Tensor, fmt: str) -> torch.Tensor:
    """Turn values that are already on the grid into their bit pattern (sign|exponent|mantissa)."""
    f = FORMATS[fmt]
    sign = torch.signbit(v).to(torch.int32)        # signbit also catches -0.0
    a = v.abs()
    min_exp = 1 - f["bias"]
    e = exponent(a).clamp(min=min_exp)
    normal = a >= 2.0 ** min_exp
    exp_field = torch.where(normal, e + f["bias"], torch.zeros_like(e))
    frac = torch.where(normal, a / torch.exp2(e) - 1, a / 2.0 ** min_exp)   # 1.m or 0.m
    man_field = torch.round(frac * 2 ** f["m"])
    bits = (sign << (f["e"] + f["m"])) | (exp_field.to(torch.int32) << f["m"]) | man_field.to(torch.int32)
    return torch.where(a == 0, sign << (f["e"] + f["m"]), bits)


# ---------------------------------------------------------------------------------------------
# 2. The formats
# ---------------------------------------------------------------------------------------------
def int8_quant(w, per_channel: bool):
    amax = w.abs().amax(dim=1, keepdim=True) if per_channel else w.abs().max()
    s = amax.float().clamp(min=1e-12) / 127
    q = torch.round(w.float() / s).clamp(-127, 127).to(torch.int8)
    return q, s


def fp8_quant(w, fmt):
    s = w.abs().max().float() / FORMATS[fmt]["max"]       # per-tensor scale: biggest value -> format max
    return round_to_float(w.float() / s, fmt), s


def mxfp4_quant(w):
    """MXFP4: blocks of 32 share an E8M0 scale (a pure power of two)."""
    R, C = w.shape
    b = w.float().view(R, C // 32, 32)
    amax = b.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    scale_exp = exponent(amax) - 2           # 2 = exponent of FP4's max (6 = 1.5 * 2^2)
    s = torch.exp2(scale_exp)
    q = round_to_float(b / s, "E2M1")
    return q.view(R, C), s, (scale_exp + 127).to(torch.uint8)   # E8M0 stores exponent + 127


def nvfp4_quant(w):
    """NVFP4: blocks of 16 share an FP8 E4M3 scale, plus one FP32 scale per tensor."""
    R, C = w.shape
    b = w.float().view(R, C // 16, 16)
    g = w.abs().max().float() / (6 * 448)                   # global scale so block scales fit E4M3
    bs = round_to_float(b.abs().amax(-1, keepdim=True) / 6 / g, "E4M3")   # FP8 block scale
    q = round_to_float(b / (bs * g).clamp(min=1e-30), "E2M1")
    return q.view(R, C), bs, g


def pack_fp4(q):
    """FP4 values -> 4-bit codes -> 2 per byte (element 2i in the low nibble)."""
    codes = encode_float(q, "E2M1").to(torch.uint8)
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def deq_nvfp4(q, bs, g):
    R, C = q.shape
    return (q.view(R, C // 16, 16) * bs * g).view(R, C)


def deq_mx(q, s):
    R, C = q.shape
    return (q.view(R, C // 32, 32) * s).view(R, C)


# ---------------------------------------------------------------------------------------------
# 3. Checks: our bits vs PyTorch's casts, and our NVFP4 bytes vs the tensor cores
# ---------------------------------------------------------------------------------------------
def check_against_torch():
    rows = []
    x = torch.randn(1 << 20, device=dev) * 50
    for fmt, dt in (("E4M3", torch.float8_e4m3fn), ("E5M2", torch.float8_e5m2)):
        ours = encode_float(round_to_float(x, fmt), fmt)
        theirs = x.clamp(-FORMATS[fmt]["max"], FORMATS[fmt]["max"]).to(dt).view(torch.uint8).to(torch.int32)
        rows.append({"check": f"FP8 {fmt}: our bit patterns vs torch .to({str(dt).split('.')[-1]})",
                     "values": x.numel(), "identical": f"{100 * (ours == theirs).float().mean().item():.4f}%"})
    # FP4: compare with the codes from common/formats.py (which breaks ties differently)
    w = torch.randn(1024, 1024, device=dev)
    q, bs, g = nvfp4_quant(w)
    ours = pack_fp4(q)
    ref_packed, ref_bs, ref_g = ref_nvfp4_quantize(w)
    same_scales = (bs.squeeze(-1).to(torch.float8_e4m3fn).view(torch.uint8) == ref_bs.view(torch.uint8)).float().mean().item()
    rows.append({"check": "NVFP4 block scales vs common/formats.py", "values": ref_bs.numel(),
                 "identical": f"{100 * same_scales:.4f}%"})
    same = (ours == ref_packed.view(torch.uint8)).float().mean().item()
    rows.append({"check": "NVFP4 packed bytes vs common/formats.py", "values": ours.numel(),
                 "identical": f"{100 * same:.4f}%"})
    return rows


def check_on_tensor_cores(W):
    """Feed OUR packed bytes and scales to the FP4 tensor cores (torch._scaled_mm) and compare with
    our own dequantize-then-matmul in FP32. If the formats agree, so do the results."""
    M = 256
    A = torch.randn(M, W.shape[1], device=dev)
    (qa, sa, ga), (qw, sw, gw) = nvfp4_quant(A), nvfp4_quant(W.float())
    pa = pack_fp4(qa).view(torch.float4_e2m1fn_x2)
    pw = pack_fp4(qw).view(torch.float4_e2m1fn_x2)
    sa8 = sa.squeeze(-1).to(torch.float8_e4m3fn)
    sw8 = sw.squeeze(-1).to(torch.float8_e4m3fn)
    hw = torch._scaled_mm(pa, pw.t(), to_blocked(sa8), to_blocked(sw8), out_dtype=torch.float32) * (ga * gw)
    sw_ref = deq_nvfp4(qa, sa, ga) @ deq_nvfp4(qw, sw, gw).T
    exact = A @ W.float().T
    return {
        "tensor cores vs our dequant+matmul (rel. diff)": f"{((hw - sw_ref).norm() / sw_ref.norm()).item():.2e}",
        "tensor cores vs exact FP32 (rel. error)": f"{((hw - exact).norm() / exact.norm()).item():.2%}",
    }


# ---------------------------------------------------------------------------------------------
# 4. Real weights: read Qwen3-8B safetensors by hand (8-byte header length + JSON + raw bytes)
# ---------------------------------------------------------------------------------------------
def model_dir():
    hub = os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface")) + "/hub"
    snaps = glob.glob(f"{hub}/models--Qwen--Qwen3-8B/snapshots/*/model.safetensors.index.json")
    return pathlib.Path(snaps[0]).parent if snaps else None


def load_tensor(mdir, name):
    index = json.loads((mdir / "model.safetensors.index.json").read_text())
    shard = mdir / index["weight_map"][name]
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]          # little-endian u64: header size
        header = json.loads(f.read(n))
        meta = header[name]
        start, end = meta["data_offsets"]
        f.seek(8 + n + start)
        raw = f.read(end - start)
    assert meta["dtype"] == "BF16"
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(meta["shape"]).to(dev)


def kurtosis(x):
    x = x.float().flatten()
    z = (x - x.mean()) / x.std()
    return (z ** 4).mean().item()


def metrics(w, w_hat, X):
    w, w_hat = w.float(), w_hat.float()
    err = w_hat - w
    y, y_hat = X @ w.T, X @ w_hat.T
    return {
        "weight rel. error": (err.norm() / w.norm()).item(),
        "SNR dB": 10 * math.log10((w.pow(2).sum() / err.pow(2).sum()).item()),
        "cosine": torch.nn.functional.cosine_similarity(w.flatten(), w_hat.flatten(), dim=0).item(),
        "output rel. error (W·x)": ((y_hat - y).norm() / y.norm()).item(),
    }


def all_formats(w):
    q8t, s8t = int8_quant(w, False)
    q8c, s8c = int8_quant(w, True)
    e4, s4 = fp8_quant(w, "E4M3")
    e5, s5 = fp8_quant(w, "E5M2")
    mq, ms, _ = mxfp4_quant(w)
    nq, nbs, ng = nvfp4_quant(w)
    return {
        "INT8 per-tensor (8)": q8t.float() * s8t,
        "INT8 per-channel (8)": q8c.float() * s8c,
        "FP8 E4M3 per-tensor (8)": e4 * s4,
        "FP8 E5M2 per-tensor (8)": e5 * s5,
        "MXFP4 (4.25)": deq_mx(mq, ms),
        "NVFP4 (4.5)": deq_nvfp4(nq, nbs, ng),
    }


def stats(name, w):
    col_amax = w.float().abs().amax(0)                     # per input channel
    return {"tensor": name, "shape": "x".join(map(str, w.shape)), "std": f"{w.float().std().item():.4f}",
            "max / std": (w.float().abs().max() / w.float().std()).item(), "kurtosis": kurtosis(w),
            "input channels > 5x median max": int((col_amax > 5 * col_amax.median()).sum().item())}


def main():
    save_table(check_against_torch(), RES / "bit_checks", "1. Our formats vs PyTorch's casts")

    mdir = model_dir()
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight",
             "model.layers.18.self_attn.q_proj.weight", "model.layers.18.mlp.down_proj.weight"]
    if mdir is None:
        print("Qwen3-8B not found in the Hugging Face cache: run `hf download Qwen/Qwen3-8B` first.")
        sys.exit(1)
    W = {n.replace("model.layers.", "L").replace(".weight", "").replace("self_attn.", "").replace("mlp.", ""):
         load_tensor(mdir, n) for n in names}

    hw = check_on_tensor_cores(W["L18.q_proj"])
    save_table([{"check": k, "result": v} for k, v in hw.items()], RES / "tensor_core_check",
               "2. Our NVFP4 bytes on the FP4 tensor cores (L18.q_proj x random activations)")

    # the bytes of one real block
    w = W["L18.q_proj"]
    q, bs, g = nvfp4_quant(w)
    blk = w[0, :16].float()
    packed = pack_fp4(q[:1, :16])[0]
    lines = ["### 3. One real NVFP4 block: L18.q_proj, row 0, values 0-15", "",
             "```",
             "BF16 values   : " + " ".join(f"{v:+.4f}" for v in blk.tolist()),
             f"block max     : {blk.abs().max().item():.5f}",
             f"global scale  : {g.item():.4e}  (FP32, one per tensor)",
             f"block scale   : {bs[0, 0, 0].item():.4f}  (stored as FP8 E4M3 byte 0x{int(bs[0,0,0].to(torch.float8_e4m3fn).view(torch.uint8)):02x})",
             "FP4 values    : " + " ".join(f"{v:+.1f}" for v in q[0, :16].tolist()),
             "4-bit codes   : " + " ".join(f"{int(c):x}" for c in encode_float(q[0, :16], "E2M1").tolist()),
             "packed bytes  : " + " ".join(f"{int(b):02x}" for b in packed.tolist()) + "   (8 bytes + 1 scale byte = 16 values)",
             "dequantized   : " + " ".join(f"{v:+.4f}" for v in deq_nvfp4(q[:1, :16], bs[:1, :1], g)[0].tolist()),
             "```", ""]
    (RES / "real_block.md").write_text("\n".join(lines))
    print("\n".join(lines))

    rows = [stats(n, t) for n, t in W.items()]
    gauss = torch.randn_like(W["L18.q_proj"].float()) * W["L18.q_proj"].float().std()
    rows.append(stats("Gaussian, same shape/std", gauss))
    save_table(rows, RES / "weight_stats", "4. What real weights look like")

    X = torch.randn(512, 4096, device=dev)
    err_rows = []
    for name, t in list(W.items()) + [("Gaussian", gauss)]:
        Xn = X if t.shape[1] == 4096 else torch.randn(512, t.shape[1], device=dev)
        for fname, w_hat in all_formats(t).items():
            r = {"tensor": name, "format (bits/value)": fname}
            r.update(metrics(t, w_hat, Xn))
            err_rows.append(r)
    for r in err_rows:
        r["weight rel. error"] = f"{100 * r['weight rel. error']:.2f}%"
        r["output rel. error (W·x)"] = f"{100 * r['output rel. error (W·x)']:.2f}%"
        r["cosine"] = f"{r['cosine']:.5f}"
    save_table(err_rows, RES / "format_errors", "5. Error of every format on real and random weights")

    # chart: a real weight row seen through its NVFP4 block scales
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n, t in (("L18.down_proj", W["L18.down_proj"]), ("Gaussian", gauss)):
        ax[0].hist(t.float().flatten().cpu().numpy(), bins=400, histtype="step", log=True, density=True, label=n)
    ax[0].set_title("Raw weights (log density): real weights have long tails")
    ax[0].set_xlabel("weight value")
    ax[0].legend()
    t = W["L18.down_proj"].float()
    _, bs2, g2 = nvfp4_quant(t)
    scaled = (t.view(t.shape[0], -1, 16) / (bs2 * g2)).flatten().cpu().numpy()
    ax[1].hist(scaled, bins=300, color="tab:blue", alpha=0.7)
    for v in (0, 0.5, 1, 1.5, 2, 3, 4, 6):
        for s in (1, -1):
            ax[1].axvline(s * v, color="red", lw=0.8, alpha=0.6)
    ax[1].set_title("L18.down_proj divided by its NVFP4 block scales\nred lines = the 15 FP4 values")
    ax[1].set_xlabel("value / (block scale x global scale)")
    plt.tight_layout()
    plt.savefig(RES / "fp4_grid.png", dpi=120)
    print("saved", RES / "fp4_grid.png")


if __name__ == "__main__":
    main()
