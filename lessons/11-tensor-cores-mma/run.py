"""Lesson 11: tensor cores by hand. BF16 GEMM with the WMMA API, then raw PTX
(mma.sync + ldmatrix + cp.async), then FP8 (mma.sync .e4m3). Compared with cuBLAS,
plus the SASS each kernel compiles to, and which tensor-core instruction families sm_121 accepts."""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common.bench import save_table, time_cuda
from common.formats import fp8_quantize

HERE = pathlib.Path(__file__).parent
BUILD = HERE / "build"
RES = HERE / "results"
NVCC = "/usr/local/cuda/bin/nvcc"
CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"
# "-gencode arch=compute_121a,code=sm_121a" keeps the arch-specific "a" target for PTX too.
ARCH = ["-gencode", "arch=compute_121a,code=sm_121a"]
SIZES = [4096, 8192]

KERNELS = {
    "1_wmma_naive": "WMMA 16x16x16, fragments loaded from global memory",
    "2_wmma_smem": "WMMA + 128x128 shared-memory tiles",
    "3_mma_ldmatrix": "PTX mma.sync m16n8k16 + ldmatrix, cp.async, no overlap",
    "4_mma_pipelined": "same + 2-stage cp.async pipeline (double buffering)",
    "5_mma_swizzled": "same + grouped block order for L2 reuse",
    "6_mma_fp8": "same kernel, FP8 E4M3 inputs (mma.sync m16n8k32)",
    "cuBLAS_bf16": "cuBLAS BF16 (cublasGemmEx)",
}


def build():
    BUILD.mkdir(exist_ok=True)
    exe = BUILD / "hgemm"
    subprocess.run([NVCC, "-O3", *ARCH, "-o", str(exe), str(HERE / "hgemm.cu"), "-lcublas"], check=True)
    return exe


def run_gemms(exe):
    res = {}
    raw = ""
    for s in SIZES:
        out = subprocess.run([str(exe), str(s)], capture_output=True, text=True, check=True).stdout
        print(out)
        raw += out
        for line in out.splitlines():
            if line.startswith("RESULT"):
                _, name, size, ms, tflops, err = line.split()
                res[(name, int(size))] = (float(ms), float(tflops), err)
    (RES / "gemm_output.txt").write_text(raw)
    return res


def run_sweep(exe):
    """Pipeline depth vs occupancy at 4096^3 (BF16)."""
    out = subprocess.run([str(exe), "4096"], capture_output=True, text=True, check=True,
                         env={**__import__("os").environ, "SWEEP": "1"}).stdout
    occ = {}
    for line in out.splitlines():
        if line.startswith("OCCUPANCY") and "fp8=0" in line and "swizzle=0" in line:
            kv = dict(x.split("=") for x in line.split()[1:])
            occ[(int(kv["stages"]), int(kv["rowbytes"]))] = (int(kv["smem"]), int(kv["blocks_per_SM"]))
    rows, cub = [], None
    for line in out.splitlines():
        if line.startswith("RESULT cuBLAS"):
            cub = float(line.split()[4])
        if line.startswith("RESULT mma_s"):
            name, tflops = line.split()[1], float(line.split()[4])
            st, kb = name.split("_")[1:]
            st, rb = int(st[1:]), int(kb[1:-1])
            smem, blocks = occ[(st, rb)]
            rows.append({"stages": st, "K bytes per tile row": rb, "BF16 values per tile row": rb // 2,
                         "shared memory per block (KB)": smem // 1024, "blocks per SM": blocks,
                         "TFLOPS 4096³": tflops, "% of cuBLAS": round(100 * tflops / cub, 1)})
    save_table(rows, RES / "pipeline_sweep", "Pipeline depth vs occupancy (BF16 mma.sync, 4096³)")


def torch_baselines():
    out = {}
    for s in SIZES:
        a = torch.randn(s, s, device="cuda")
        b = torch.randn(s, s, device="cuda")
        a16, b16 = a.bfloat16(), b.bfloat16()
        t = time_cuda(lambda: a16 @ b16.T, warmup=3, iters=20)
        out[("torch_bf16", s)] = 2 * s**3 / t / 1e12
        (a8, sa), (b8, sb) = fp8_quantize(a), fp8_quantize(b)
        t = time_cuda(lambda: torch._scaled_mm(a8, b8.T, sa, sb, out_dtype=torch.bfloat16), warmup=3, iters=20)
        out[("torch_fp8", s)] = 2 * s**3 / t / 1e12
        del a, b, a16, b16, a8, b8
    return out


def sass_table(exe):
    """Count tensor-core (HMMA/QMMA), ldmatrix (LDSM) and cp.async (LDGSTS) instructions per kernel."""
    sass = subprocess.run([CUOBJDUMP, "-sass", str(exe)], capture_output=True, text=True, check=True).stdout
    names = {"k1_wmma_naive": "1_wmma_naive", "k2_wmma_smem": "2_wmma_smem", "k_mmaILi1ELb0ELi64ELb0E": "3_mma_ldmatrix",
             "k_mmaILi2ELb0ELi64ELb0E": "4_mma_pipelined", "k_mmaILi2ELb0ELi64ELb1E": "5_mma_swizzled",
             "k_mmaILi2ELb1ELi64ELb1E": "6_mma_fp8"}
    rows, func, examples = {}, None, {}
    for line in sass.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            func = next((v for k, v in names.items() if k in m.group(1)), None)
            continue
        if func is None:
            continue
        m = re.search(r"\b(HMMA|QMMA|LDSM|LDGSTS)[.\w]*", line)
        if m:
            rows.setdefault(func, {}).setdefault(m.group(0), 0)
            rows[func][m.group(0)] += 1
            if m.group(1) in ("HMMA", "QMMA") and func not in examples:
                examples[func] = re.sub(r"\s+", " ", line.split("*/", 1)[1].split("/*")[0]).strip()
    table = []
    for func in names.values():
        ops = rows.get(func, {})
        table.append({"kernel": func, "tensor-core op": ", ".join(f"{k} ×{v}" for k, v in ops.items() if k[:4] in ("HMMA", "QMMA")),
                      "ldmatrix (LDSM)": sum(v for k, v in ops.items() if k.startswith("LDSM")),
                      "cp.async (LDGSTS)": sum(v for k, v in ops.items() if k.startswith("LDGSTS")),
                      "example": examples.get(func, "")})
    return table


def probe_table():
    """Try to compile each tensor-core instruction family for four GPUs."""
    probes = {"mma.sync BF16 (warp, Ampere+)": "MMA_BF16", "mma.sync FP8 (warp, Ada+)": "MMA_FP8",
              "wgmma (warpgroup, Hopper)": "WGMMA", "tcgen05 / TMEM (Blackwell datacenter)": "TCGEN05"}
    archs = {"sm_121a (GB10)": "121a", "sm_120a (RTX 50)": "120a", "sm_100a (B200)": "100a", "sm_90a (H100)": "90a"}
    rows, first_error = [], ""
    for label, flag in probes.items():
        row = {"instruction family": label}
        for alabel, a in archs.items():
            r = subprocess.run([NVCC, "-c", "-gencode", f"arch=compute_{a},code=sm_{a}", f"-DPROBE_{flag}",
                                "-o", "/dev/null", str(HERE / "arch_probe.cu")], capture_output=True, text=True)
            ok = r.returncode == 0
            row[alabel] = "✅" if ok else "❌"
            if not ok and a == "121a" and flag == "TCGEN05":
                first_error = next((l for l in r.stderr.splitlines() if "error" in l), "")
                first_error = re.sub(r".*error\s*:\s*", "", first_error)
        rows.append(row)
    return rows, first_error


def main():
    RES.mkdir(exist_ok=True)
    exe = build()
    res = run_gemms(exe)
    run_sweep(exe)
    tb = torch_baselines()

    rows = []
    for name, what in KERNELS.items():
        row = {"kernel": name, "what": what}
        for s in SIZES:
            r = res.get((name, s))
            row[f"TFLOPS {s}³"] = r[1] if r else "skipped"
            row[f"% of cuBLAS BF16 {s}³"] = round(100 * r[1] / res[("cuBLAS_bf16", s)][1], 1) if r else "-"
        r4 = res.get((name, 4096))
        row["max rel err vs cuBLAS"] = r4[2] if r4 else "-"
        rows.append(row)
    for key, label in [("torch_bf16", "torch BF16 a @ b.T"), ("torch_fp8", "torch._scaled_mm FP8 (cuBLASLt)")]:
        row = {"kernel": label, "what": "PyTorch reference"}
        for s in SIZES:
            row[f"TFLOPS {s}³"] = round(tb[(key, s)], 1)
            row[f"% of cuBLAS BF16 {s}³"] = round(100 * tb[(key, s)] / res[("cuBLAS_bf16", s)][1], 1)
        row["max rel err vs cuBLAS"] = "-"
        rows.append(row)
    save_table(rows, RES / "tensor_core_gemm", f"BF16 / FP8 GEMM on tensor cores, {torch.cuda.get_device_name(0)}")

    save_table(sass_table(exe), RES / "sass", "Tensor-core instructions in the compiled SASS (cuobjdump -sass)")
    probes, err = probe_table()
    save_table(probes, RES / "arch_probe", "Does nvcc accept this instruction family for this GPU?")
    if err:
        print(f"\nsm_121a tcgen05 error: {err}")
        (RES / "arch_probe.md").write_text((RES / "arch_probe.md").read_text() + f"\nnvcc on sm_121a: `{err}`\n")

    # chart: the ladder at 8192^3 (4096^3 for the naive kernel, which is skipped at 8192)
    labels, vals = [], []
    for name in KERNELS:
        r = res.get((name, 8192)) or res.get((name, 4096))
        labels.append(name if (name, 8192) in res else name + " (4096³)")
        vals.append(r[1])
    labels.append("torch FP8 (cuBLASLt)")
    vals.append(tb[("torch_fp8", 8192)])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#9aa5b1"] * 5 + ["#e07b39", "#2f6fdf", "#2f6fdf"]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    for bar, v in zip(bars, vals[::-1]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2, f"{v:.0f}", va="center")
    ax.set_xlabel("TFLOPS")
    ax.set_title("Tensor cores by hand vs cuBLAS, 8192³ on GB10")
    ax.set_xlim(0, max(vals) * 1.15)
    fig.tight_layout()
    fig.savefig(RES / "tensor_core_gemm.png", dpi=120)


if __name__ == "__main__":
    main()
