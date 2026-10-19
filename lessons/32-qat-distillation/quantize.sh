#!/bin/bash
# Lesson 32: NVFP4 checkpoints from the merged models, with lesson 18's image and recipe.
#   bash lessons/32-qat-distillation/quantize.sh models/qwen3-8b-qat-merged models/qwen3-8b-distill-merged
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=bi-llmc:0.13.0
docker image inspect $IMG >/dev/null 2>&1 || docker build -t $IMG lessons/18-llm-compressor
HF=${HF_HOME:-$HOME/.cache/huggingface}
docker run --rm --name bi-llmc-l32 --gpus all --ipc=host --memory ${BI_MEM:-70g} \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf -v "$PWD":/work -v "$HF":/hf -w /work \
  $IMG python3 lessons/32-qat-distillation/quantize.py "$@"
