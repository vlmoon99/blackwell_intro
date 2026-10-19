#!/usr/bin/env bash
# Lesson 13: profile one GEMM kernel launch of each kind with Nsight Compute (ncu).
#
# ncu reads the GPU's hardware performance counters. On this machine that is admin-only
# (/proc/driver/nvidia/params: RmProfilingAdminOnly: 1), so run it with sudo:
#
#     sudo lessons/13-cutlass-and-profiling/profile.sh
#
# Run `uv run -q lessons/13-cutlass-and-profiling/run.py` once first (it builds everything).
# Output: build/ncu_*.ncu-rep (open them in the Nsight Compute GUI) and results/ncu_*.txt (text).
set -euo pipefail
cd "$(dirname "$0")/../.."
L=lessons/13-cutlass-and-profiling
PY="$PWD/.venv/bin/python"
NCU=/usr/local/cuda/bin/ncu
mkdir -p "$L/build" "$L/results"

# The sections we read in the README: speed of light (SM vs memory), what the compute pipes did
# (including the tensor pipe), the memory hierarchy, occupancy, and the roofline chart.
SECTIONS=(--section SpeedOfLight --section SpeedOfLight_RooflineChart --section ComputeWorkloadAnalysis
          --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats --section WarpStateStats)

profile() {   # name, kernel-name regex, command...
  local name=$1 regex=$2; shift 2
  echo "== $name"
  "$NCU" --set full -k "regex:$regex" --launch-skip 2 --launch-count 1 -f -o "$L/build/ncu_$name" "$@" > /dev/null
  # newer ncu versions write a compressed .ncu-repz instead of .ncu-rep
  local rep; rep=$(ls "$L/build/ncu_$name".ncu-rep* | head -1)
  "$NCU" --import "$rep" --page details "${SECTIONS[@]}" > "$L/results/ncu_$name.txt"
  echo "   -> $L/results/ncu_$name.txt"
}

[ -n "${SKIP_CUBLAS:-}" ] || profile cublas_nvfp4  "cutlass3x_sm120.*block_scaled" "$PY" "$L/workload.py" --only cublas
profile ours_nvfp4    "gemm_fp4_kernel"                "$PY" "$L/workload.py" --only ours
profile cutlass_nvfp4 "GemmUniversal|device_kernel"    "$L/build/bin/cutlass_nvfp4" --m=4096 --n=4096 --k=4096 --iterations=5 --swizzle=8

# files created by root -> give them back to you
if [ -n "${SUDO_USER:-}" ]; then
  chown "$SUDO_USER":"$SUDO_USER" "$L"/build/ncu_*.ncu-rep* "$L"/results/ncu_*.txt
fi
echo "done. Quick view:  grep -E 'Compute \(SM\) Throughput|Memory Throughput|DRAM Throughput|Achieved Occupancy|Registers Per Thread|Duration' $L/results/ncu_*.txt"
