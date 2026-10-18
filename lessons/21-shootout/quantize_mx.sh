#!/bin/bash
# Lesson 21: MXFP4 (W4A4) and MXFP4A16 checkpoints with llm-compressor (image from lesson 18).
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=bi-llmc:0.13.0
docker image inspect $IMG >/dev/null 2>&1 || docker build -t $IMG lessons/18-llm-compressor
HF=${HF_HOME:-$HOME/.cache/huggingface}
docker run --rm --name bi-llmc-mx --gpus all --ipc=host --memory ${BI_MEM:-70g} \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf -v "$PWD":/work -v "$HF":/hf -w /work \
  $IMG python3 lessons/21-shootout/quantize_mx.py "$@"
