"""Lesson 01: look inside GB10 - GPU units, CPU cores, and the shared (unified) memory."""
import os
import subprocess

import torch

p = torch.cuda.get_device_properties(0)
sms = p.multi_processor_count
print("=== GPU (Blackwell, sm_%d%d) ===" % (p.major, p.minor))
print(f"Streaming Multiprocessors (SMs): {sms}")
print(f"CUDA cores  (128 per SM)       : {sms * 128}")
print(f"Tensor cores (4 per SM, 5th gen): {sms * 4}")
print(f"L2 cache                       : {p.L2_cache_size / 2**20:.0f} MiB")
print(f"Max threads per SM             : {p.max_threads_per_multi_processor}")
print(f"Threads that can be resident   : {sms * p.max_threads_per_multi_processor:,}")
print(f"Registers per SM               : {p.regs_per_multiprocessor:,} x 32-bit = "
      f"{p.regs_per_multiprocessor * 4 / 1024:.0f} KiB")
print(f"Shared memory per SM           : {p.shared_memory_per_multiprocessor / 1024:.0f} KiB")
print(f"Warp size                      : {p.warp_size}")
smi = subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm,clocks.sm,power.draw,temperature.gpu",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print(f"max SM clock, current clock, power, temp: {smi}")

print("\n=== CPU (Grace, Arm) ===")
lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
for line in lscpu.splitlines():
    if line.strip().startswith(("Model name", "Core(s) per socket", "CPU max MHz")):
        print(" ", " ".join(line.split()))
print(f"  total CPU cores: {os.cpu_count()}")

print("\n=== Unified memory: CPU and GPU share ONE pool ===")
def meminfo_avail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
free, total = torch.cuda.mem_get_info()
print(f"GPU says free: {free / 2**30:6.1f} GiB | Linux says MemAvailable: {meminfo_avail_gib():6.1f} GiB")
x = torch.empty(16 * 2**30, dtype=torch.uint8, device="cuda")  # 16 GiB on the 'GPU'
x.fill_(1)
free2, _ = torch.cuda.mem_get_info()
print(f"after a 16 GiB GPU tensor:")
print(f"GPU says free: {free2 / 2**30:6.1f} GiB | Linux says MemAvailable: {meminfo_avail_gib():6.1f} GiB")
print("-> both numbers dropped: there is no separate 'VRAM', the GPU allocation came out of system RAM.")
del x
torch.cuda.empty_cache()
