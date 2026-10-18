#!/bin/bash
# Lesson 20 · Step 2: build the own-recipe checkpoints with llm-compressor (image from lesson 18).
#   bash lessons/20-own-recipe/quantize.sh            # imatrix + mixed
#   bash lessons/20-own-recipe/quantize.sh mixed      # just one
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=bi-llmc:0.13.0
docker image inspect $IMG >/dev/null 2>&1 || docker build -t $IMG lessons/18-llm-compressor
HF=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p models
docker run --rm --name bi-llmc-own --gpus all --ipc=host --memory ${BI_MEM:-70g} \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$PWD":/work -v "$HF":/hf -w /work \
  $IMG python3 lessons/20-own-recipe/quantize.py "$@"
