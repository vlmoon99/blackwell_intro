#!/bin/bash
# Extra for lesson 20 E: run probe.py in the llm-compressor image (lesson 18). Needs models/qwen3-8b-own-imatrix-a16*
# and models/qwen3-8b-nvfp4a16 (lesson 18/20 checkpoints).
set -euo pipefail
cd "$(dirname "$0")/../.."
HF=${HF_HOME:-$HOME/.cache/huggingface}
docker run --rm --name bi-x20 --gpus all --ipc=host --memory 70g --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -v "$PWD":/work -v "$HF":/hf -w /work bi-llmc:0.13.0 \
  python3 extras/20-imatrix-norm2/probe.py
