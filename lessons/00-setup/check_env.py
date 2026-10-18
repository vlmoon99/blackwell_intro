"""Lesson 00: check that Python, PyTorch, CUDA and the GPU all work together."""
import shutil
import subprocess

import torch

print(f"PyTorch       : {torch.__version__}")
print(f"CUDA (torch)  : {torch.version.cuda}")
print(f"GPU visible   : {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "No GPU found - check the driver with `nvidia-smi`"

p = torch.cuda.get_device_properties(0)
major, minor = p.major, p.minor
print(f"GPU           : {p.name}")
print(f"Compute cap.  : {major}.{minor}  (sm_{major}{minor})")
print(f"SMs           : {p.multi_processor_count}")
print(f"GPU memory    : {p.total_memory / 2**30:.0f} GiB (unified with the CPU on GB10)")
print(f"L2 cache      : {p.L2_cache_size / 2**20:.0f} MiB")
print(f"Torch built for: {torch.cuda.get_arch_list()}")

# PyTorch wheels ship sm_120 code; sm_121 (GB10) runs it because it is the same family.
if f"sm_{major}{minor}" not in torch.cuda.get_arch_list():
    print(f"  note: no native sm_{major}{minor} build, running compatible sm_{major}x code")

# tiny smoke test: one matmul on the GPU, compared with the CPU
a = torch.randn(256, 256)
b = torch.randn(256, 256)
err = (a.cuda() @ b.cuda()).cpu().sub(a @ b).abs().max().item()
print(f"GPU vs CPU matmul max diff: {err:.2e}  {'OK' if err < 1e-2 else 'MISMATCH'}")

# low-precision dtypes we will use later
for name in ["float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu", "float4_e2m1fn_x2"]:
    print(f"dtype torch.{name:18s}: {'yes' if hasattr(torch, name) else 'NO'}")

nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
try:
    v = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    print(f"nvcc          : {v}  (needed from Part 5)")
except FileNotFoundError:
    print("nvcc          : not found (needed from Part 5, CUDA C++)")
