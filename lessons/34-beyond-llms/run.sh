#!/bin/bash
# Lesson 34: embeddings, image diffusion, speech, then the napkin roofline. One container per workload.
#   bash lessons/34-beyond-llms/run.sh            # ~4 min on an idle GB10 (measured, after downloads)
#   bash lessons/34-beyond-llms/run.sh --smoke    # plumbing check, ~3 min, nothing kept
set -euo pipefail
cd "$(dirname "$0")/../.."
L=lessons/34-beyond-llms
HF=${HF_HOME:-$HOME/.cache/huggingface}
docker image inspect bi-beyond:local >/dev/null 2>&1 || docker build -t bi-beyond:local $L
[ -f models/beyond/librispeech/index.json ] || uv run -q $L/prepare_data.py
# weights (~9 GB): one --include per pattern
# a download fails if a cache folder isn't writable (e.g. created by a root container); keep an existing snapshot then
have() { ls "$HF"/hub/models--${1//\//--}/snapshots/*/config.json >/dev/null 2>&1; }
have Qwen/Qwen3-Embedding-0.6B || hf download Qwen/Qwen3-Embedding-0.6B >/dev/null
hf download BAAI/bge-m3 --include "*.json" --include "*.model" --include "pytorch_model.bin" >/dev/null   # skip the 2 GB onnx copy
hf download stabilityai/sdxl-turbo --include "*.json" --include "*.txt" --include "tokenizer*/*" \
  --include "text_encoder/model.fp16.safetensors" --include "text_encoder_2/model.fp16.safetensors" \
  --include "unet/diffusion_pytorch_model.fp16.safetensors" --include "vae/diffusion_pytorch_model.fp16.safetensors" >/dev/null
hf download openai/whisper-large-v3-turbo --include "*.json" --include "*.txt" --include "model.safetensors" >/dev/null
dock() {
  docker run --rm --name bi-34 --gpus all --ipc=host --memory ${BI_MEM:-70g} --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -v "$PWD":/work -v "$HF":/hf -w /work bi-beyond:local "$@"
}
for s in embeddings diffusion speech; do
  echo "== $s $(date)"
  dock python3 $L/$s.py "$@"
done
uv run -q $L/napkin.py
echo "== done $(date)"
