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
docker run --rm --name bi-38-quant --gpus all --ipc=host --memory ${BI_MEM:-105g} --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -v "$HF":/hf -v "$PWD":/work -w /work --entrypoint python3 \
  $IMG lessons/38-capstone/quantize_own.py --out $OUT "$@"
