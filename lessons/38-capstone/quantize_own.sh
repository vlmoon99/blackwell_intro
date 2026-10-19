#!/bin/bash
# Lesson 38: build our own NVFP4 checkpoint of Qwen3.6-35B-A3B (needs the BF16 model, ~70 GB, in the HF cache).
#   bash lessons/38-capstone/quantize_own.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=bi-modelopt:local
docker image inspect $IMG >/dev/null 2>&1 || docker build -t $IMG lessons/17-modelopt
HF=${HF_HOME:-$HOME/.cache/huggingface}
OUT=${OUT:-models/qwen3.6-35b-a3b-own-nvfp4}
mkdir -p models lessons/38-capstone/results
# GB10 shares one 128 GB pool between CPU and GPU. transformers v5 by default reads every tensor on 4 threads ahead of
# the step that stacks the 256 experts per layer, so reads pile up: earlyoom killed the load at 59%.
# HF_DEACTIVATE_ASYNC_LOAD=1 reads each tensor only when it is needed.
docker run --rm --name bi-38-quant --gpus all --ipc=host --memory ${BI_MEM:-105g} --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_DEACTIVATE_ASYNC_LOAD=1 -v "$HF":/hf -v "$PWD":/work -w /work --entrypoint python3 \
  $IMG lessons/38-capstone/quantize_own.py --out $OUT "$@"

