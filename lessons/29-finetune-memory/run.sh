#!/bin/bash
# Lesson 29: run memory.py inside the fine-tuning image (peft + bitsandbytes on the GB10 vLLM image's torch).
#   bash lessons/29-finetune-memory/run.sh [--smoke]
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=bi-ft:local
docker image inspect $IMG >/dev/null 2>&1 || docker build -t $IMG lessons/29-finetune-memory
HF=${HF_HOME:-$HOME/.cache/huggingface}
docker run --rm --name bi-ft-memory --gpus all --ipc=host --memory ${BI_MEM:-100g} \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -v "$PWD":/work -v "$HF":/hf -w /work $IMG python3 lessons/29-finetune-memory/memory.py "$@"
