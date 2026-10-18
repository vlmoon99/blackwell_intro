#!/bin/bash
# Lesson 18: quantize Qwen3-8B with llm-compressor, one container per scheme.
#   bash lessons/18-llm-compressor/quantize.sh                 # all five schemes
#   bash lessons/18-llm-compressor/quantize.sh w4a16_gptq      # just one
# Needs: the vllm-node image (vLLM built for GB10) and Qwen/Qwen3-8B in the HF cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=bi-llmc:0.13.0
docker image inspect $IMG >/dev/null 2>&1 || docker build -t $IMG lessons/18-llm-compressor
mkdir -p models
HF=${HF_HOME:-$HOME/.cache/huggingface}
for s in "${@:-w4a16_rtn w4a16_gptq nvfp4a16 nvfp4 fp8_dynamic}"; do
  for scheme in $s; do
    echo "=== $scheme"
    docker run --rm --name bi-llmc-${scheme//_/-} --gpus all --ipc=host --memory ${BI_MEM:-70g} \
      --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf ${BI_MODEL:+-e BI_MODEL=$BI_MODEL} \
      -v "$PWD":/work -v "$HF":/hf -w /work \
      $IMG python3 lessons/18-llm-compressor/quantize.py "$scheme"
  done
done
