#!/bin/bash
# Lesson 18: sanity-check every checkpoint in vLLM (3 prompts + single-stream decode speed),
# and record which GEMM kernel vLLM picked for each scheme.
#   bash lessons/18-llm-compressor/vllm_check.sh                  # BF16 + all checkpoints
#   bash lessons/18-llm-compressor/vllm_check.sh w4a16_gptq       # just one
set -uo pipefail
cd "$(dirname "$0")/../.."
L=lessons/18-llm-compressor
PREFIX=${MODEL_PREFIX:-qwen3-8b}            # MODEL_PREFIX=test for the Qwen3-0.6B dry run
OUT=$L/results; [ "$PREFIX" = test ] && OUT=$L/build/test
mkdir -p $L/build $OUT
HF=${HF_HOME:-$HOME/.cache/huggingface}
names=${*:-bf16 w4a16_rtn w4a16_gptq nvfp4a16 nvfp4 fp8_dynamic}
for name in $names; do
  if [ "$name" = bf16 ]; then model=${BF16_MODEL:-Qwen/Qwen3-8B}; else model=/work/models/$PREFIX-$name; fi
  echo "=== $name ($model)"
  docker run --rm --name bi-vllm-${name//_/-} --gpus all --ipc=host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 ${BI_TEST:+-e BI_TEST=1} \
    -v "$PWD":/work -v "$HF":/hf -w /work \
    vllm-node:latest python3 $L/vllm_check.py "$name" "$model" > $L/build/vllm_$name.log 2>&1
  grep RESULT $L/build/vllm_$name.log || { echo "FAILED, see $L/build/vllm_$name.log"; tail -20 $L/build/vllm_$name.log; }
  # which kernels did vLLM choose? keep only the lines that say so
  grep -E "Using [A-Za-z0-9]+(Linear)?Kernel|Selected [A-Za-z0-9]+Kernel|native support for FP4" \
    $L/build/vllm_$name.log | sed -E 's/^.*(INFO|WARNING) [0-9-]+ [0-9:]+ \[[^]]*\] //' | sort -u > $OUT/vllm_kernels_$name.txt
done
