"""Lesson 13: CUTLASS's NVFP4 GEMM on GB10, compared with cuBLAS and our lesson-12 kernel,
then a first look at *where the time goes* (clock, power, Nsight Systems).

Steps:
  1. fetch CUTLASS (pinned tag) into build/, patch its GeForce-Blackwell example 79a
     (NVFP4 and an MXFP4 copy), compile for sm_121a
  2. speed + power + SM clock of: cuBLAS NVFP4, CUTLASS NVFP4, CUTLASS MXFP4, ours (lesson 12)
  3. Nsight Systems timeline: kernel names and times (no admin rights needed)
  Nsight Compute needs admin on this machine: see profile.sh.
"""
import importlib.util
import pathlib
import re
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch

from common.bench import save_table, time_cuda, time_for
from common.formats import nvfp4_quantize, to_blocked

HERE = pathlib.Path(__file__).parent
BUILD = HERE / "build"
RES = HERE / "results"
CUDA = pathlib.Path("/usr/local/cuda/bin")
CUTLASS_TAG = "v4.8.0"
CUTLASS_COMMIT = "098de2a652cf8f00fd70b2df54051c7eccbb855a"
CUTLASS = BUILD / "cutlass"
EXAMPLE = CUTLASS / "examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
SPEC_DENSE_FP4_TFLOPS = 500.0   # spec: "1 PFLOP FP4 with 2:4 sparsity" / 2
SMS = 48                        # GB10 streaming multiprocessors

# ---------------------------------------------------------------- 1. get + build CUTLASS


def get_cutlass():
    if not CUTLASS.exists():
        BUILD.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", CUTLASS_TAG,
                        "https://github.com/NVIDIA/cutlass.git", str(CUTLASS)], check=True)
    head = subprocess.run(["git", "-C", str(CUTLASS), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"CUTLASS {CUTLASS_TAG} @ {head[:10]}" + ("" if head == CUTLASS_COMMIT else "  (WARNING: not the tested commit)"))


def patch(src: str, mx: bool) -> str:
    # The example checks its result against a single-threaded CPU GEMM, which takes minutes at 8192^3.
    # Keep the check for small problems only.
    src = src.replace(
        "result.passed = verify(options);",
        "bool big = double(options.m) * options.n * options.k > 2048.0 * 2048 * 2048;\n"
        "  result.passed = big ? true : verify(options);\n"
        "  if (big) std::cout << \"  (CPU reference check skipped for this size)\" << std::endl;")
    # Expose the tile scheduler's "swizzle": launch tiles in groups so neighbours share L2 (lesson 12's v3 trick).
    src = src.replace("  int m, n, k;", "  int m, n, k;\n  int swizzle = 0;")
    src = src.replace('cmd.get_cmd_line_argument("k", k);',
                      'cmd.get_cmd_line_argument("k", k);\n    cmd.get_cmd_line_argument("swizzle", swizzle, 0);')
    src = src.replace("  return arguments;", "  arguments.scheduler.max_swizzle_size = options.swizzle;\n  return arguments;")
    if mx:
        # MXFP4 = same E2M1 values, but one power-of-two (UE8M0) scale per 32 values instead of
        # one UE4M3 scale per 16. One type change and CUTLASS picks the other instruction variant.
        src = src.replace("nv_float4_t", "mx_float4_t")
    return src


def build_cutlass() -> dict:
    out = {}
    (BUILD / "patched").mkdir(parents=True, exist_ok=True)
    (BUILD / "bin").mkdir(parents=True, exist_ok=True)
    for name, mx in (("nvfp4", False), ("mxfp4", True)):
        src = BUILD / "patched" / f"79a_{name}.cu"
        exe = BUILD / "bin" / f"cutlass_{name}"
        text = patch(EXAMPLE.read_text(), mx)
        if not src.exists() or src.read_text() != text:
            src.write_text(text)
        if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
            cmd = [str(CUDA / "nvcc"), "-std=c++17", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr",
                   "-gencode", "arch=compute_121a,code=sm_121a",
                   f"-I{CUTLASS}/include", f"-I{CUTLASS}/tools/util/include", f"-I{CUTLASS}/examples/common",
                   "-diag-suppress", "177,550,20012",
                   str(src), "-o", str(exe)]
            print(f"compiling CUTLASS {name} (about a minute)...")
            subprocess.run(cmd, check=True)
        out[name] = exe
    return out


SWIZZLE = 8   # best value from the sweep below


def run_cutlass(exe, n, iters, swizzle=SWIZZLE):
    r = subprocess.run([str(exe), f"--m={n}", f"--n={n}", f"--k={n}", f"--iterations={iters}", f"--swizzle={swizzle}"],
                       capture_output=True, text=True)
    gflops = re.search(r"GFLOPS:\s*([\d.]+)", r.stdout)
    disp = re.search(r"Disposition:\s*(\w+)", r.stdout)
    if not gflops:
        raise RuntimeError(r.stdout + r.stderr)
    return float(gflops.group(1)) / 1000, disp.group(1) if disp else "?"


# ---------------------------------------------------------------- 2. speed of light, speed, power, clock


class GpuSampler:
    """Power (W) and SM clock (MHz) from nvidia-smi, sampled in the background."""

    def __init__(self, interval=0.1):
        self.interval, self.samples, self._stop = interval, [], threading.Event()

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
                w, mhz = out.stdout.strip().splitlines()[0].split(",")
                self.samples.append((float(w), float(mhz)))
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def avg(self):
        s = self.samples[len(self.samples) // 4:] or self.samples   # skip the ramp-up
        if not s:
            return float("nan"), float("nan")
        return sum(x[0] for x in s) / len(s), sum(x[1] for x in s) / len(s)


def build_peak():
    import ctypes
    so, src = BUILD / "libpeak.so", HERE / "peak.cu"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([str(CUDA / "nvcc"), "-O3", "-gencode", "arch=compute_121a,code=sm_121a", "-shared",
                        "-Xcompiler", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.mma_peak.argtypes = [ctypes.c_int] * 4 + [ctypes.c_uint64]
    return lib


PEAK = {}


def speed_of_light():
    """Pure MMA throughput: no memory traffic at all. The real ceiling for any FP4 GEMM here."""
    lib = build_peak()
    out = torch.zeros(1, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    for sfv, name in ((16, "NVFP4 (UE4M3 scale / 16)"), (32, "MXFP4 (UE8M0 scale / 32)")):
        best = None
        for warps in (4, 8, 16):
            blocks, threads, iters = sms * 4, 32 * warps, 2000
            fn = lambda: lib.mma_peak(sfv, blocks, threads, iters, out.data_ptr())
            t, _ = time_for(fn, seconds=1)  # a short trial is too noisy to pick the best config
            flops = blocks * warps * iters * 8 * (2 * 16 * 8 * 64)
            if best is None or flops / t > best[0]:
                best = (flops / t, warps, fn, flops)
        tf, warps, fn, flops = best
        with GpuSampler() as s:
            t, _ = time_for(fn, seconds=4)
        w, mhz = s.avg()
        tf = flops / t / 1e12
        PEAK[sfv] = tf
        per_clk = flops / t / (mhz * 1e6) / sms
        PEAK["per_clk"] = per_clk
        rows.append({"instruction": name, "warps per block": warps, "TFLOPS": tf, "watts": w, "SM clock MHz": mhz,
                     "FLOPs per SM per clock": per_clk})
    return rows


def load_lesson12():
    spec = importlib.util.spec_from_file_location("lesson12", ROOT / "lessons/12-fp4-block-scaled-mma/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def speed(exes):
    l12 = load_lesson12()
    lib = l12.build()
    rows = []
    for n in (4096, 8192):
        flops = 2 * n**3
        torch.manual_seed(0)
        A, B = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
        nv_a, nv_b = nvfp4_quantize(A), nvfp4_quantize(B)
        sa_bl, sb_bl = to_blocked(nv_a[1]), to_blocked(nv_b[1])
        a, sa, _, ga = l12.q_nvfp4(A)
        b, sb, _, gb = l12.q_nvfp4(B)
        C = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)
        torch_cases = {
            "cuBLAS NVFP4 (torch._scaled_mm)":
                lambda: torch._scaled_mm(nv_a[0], nv_b[0].T, sa_bl, sb_bl, out_dtype=torch.bfloat16),
            "ours NVFP4 (lesson 12 v3)":
                lambda: l12.run_gemm(lib, 16, 3, 3, a, b, sa, sb, C, n, n, n, ga * gb),
        }
        for name, fn in torch_cases.items():
            with GpuSampler() as s:
                t, _ = time_for(fn, seconds=3)
            w, mhz = s.avg()
            tf = flops / t / 1e12
            rows.append({"size": f"{n}³", "kernel": name, "TFLOPS": tf, "watts": w, "SM clock MHz": mhz,
                         "% of measured peak": 100 * tf / PEAK[16],
                         "% of peak at its own clock": 100 * tf / (PEAK["per_clk"] * SMS * mhz * 1e6 / 1e12),
                         "% of 500 dense (spec)": 100 * tf / SPEC_DENSE_FP4_TFLOPS})
        for name, exe in exes.items():
            tf, _ = run_cutlass(exe, n, 200 if n == 4096 else 50)
            # watts/clock left empty: the example spends seconds on CPU-side setup, which would dilute them
            rows.append({"size": f"{n}³", "kernel": f"CUTLASS {name.upper()} (example 79a)", "TFLOPS": tf,
                         "watts": None, "SM clock MHz": None,
                         "% of measured peak": 100 * tf / PEAK[16 if name == "nvfp4" else 32],
                         "% of peak at its own clock": None,
                         "% of 500 dense (spec)": 100 * tf / SPEC_DENSE_FP4_TFLOPS})
        del A, B, C
        torch.cuda.empty_cache()
    return rows


def swizzle_sweep(exes):
    n, rows = 8192, []
    for sw in (0, 1, 2, 4, 8, 16):
        tf, _ = run_cutlass(exes["nvfp4"], n, 30, swizzle=sw)
        rows.append({"swizzle": sw, "size": f"{n}³", "CUTLASS NVFP4 TFLOPS": tf})
    return rows


def correctness(exes):
    rows = []
    for name, exe in exes.items():
        _, disp = run_cutlass(exe, 1024, 1)
        rows.append({"kernel": f"CUTLASS {name.upper()}", "check": "vs CPU reference GEMM, 1024³", "result": disp})
    return rows


# ---------------------------------------------------------------- 3. Nsight Systems


def nsys_kernels(tag, program):
    """Trace `program` with Nsight Systems and return the GEMM kernels it launched."""
    import csv
    rep = BUILD / ("timeline_" + re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_"))
    cmd = [str(CUDA / "nsys"), "profile", "-t", "cuda,nvtx", "--sample=none", "--cpuctxsw=none",
           "-o", str(rep), "-f", "true", *program]
    subprocess.run(cmd, check=True, capture_output=True)
    out = subprocess.run([str(CUDA / "nsys"), "stats", "-q", "--force-export=true", "-r", "cuda_gpu_kern_sum", "-f", "csv",
                          str(rep) + ".nsys-rep"], capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    hdr_i = next(i for i, l in enumerate(lines) if "Name" in l and "Instances" in l)
    rows = []
    for r in csv.DictReader(lines[hdr_i:]):
        name = r["Name"]
        if "gemm" not in name.lower():           # keep only the matmul kernels
            continue
        avg_us = float(r["Avg (ns)"]) / 1000
        short = name if len(name) < 100 else name[:97] + "..."
        rows.append({"launched by": tag, "kernel name (as the GPU sees it)": short, "calls": int(r["Instances"]),
                     "avg µs": avg_us, "TFLOPS at 4096³": 2 * 4096**3 / (avg_us * 1e-6) / 1e12})
    return rows


def nsys(exes):
    rows = nsys_kernels("PyTorch (cuBLAS) + ours", [sys.executable, str(HERE / "workload.py"), "--iters", "10"])
    rows += nsys_kernels("CUTLASS example", [str(exes["nvfp4"]), "--m=4096", "--n=4096", "--k=4096",
                                              "--iterations=10", f"--swizzle={SWIZZLE}"])
    return rows


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    get_cutlass()
    exes = build_cutlass()
    save_table(correctness(exes), RES / "cutlass_check", "1. CUTLASS correctness (its own CPU reference)")
    save_table(speed_of_light(), RES / "peak", "0. Speed of light: back-to-back FP4 MMAs, no memory traffic")
    save_table(swizzle_sweep(exes), RES / "swizzle", "2. One scheduler setting: CUTLASS NVFP4 at 8192³ vs tile swizzle")
    save_table(speed(exes), RES / "speed", f"3. Speed, power and clock (CUTLASS with swizzle={SWIZZLE})")
    try:
        save_table(nsys(exes), RES / "nsys_kernels", "4. Nsight Systems: which GEMM kernels actually ran (4096³)")
    except Exception as e:
        print("nsys step failed:", e)
