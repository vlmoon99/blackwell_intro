#!/bin/bash
# Lesson 17: quantize Qwen3-8B with ModelOpt, then load each checkpoint in vLLM.
#   lessons/17-modelopt/quantize.sh                 # fp8 nvfp4 nvfp4_awq
#   lessons/17-modelopt/quantize.sh nvfp4           # just one
# Needs: Docker with GPU access, a vLLM image built for your GPU (VLLM_IMAGE), Qwen/Qwen3-8B in the HF cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
L=lessons/17-modelopt
VLLM_IMAGE=${VLLM_IMAGE:-vllm-node:latest}
IMG=bi-modelopt:local
HF=${HF_HOME:-$HOME/.cache/huggingface}
FORMATS=${*:-fp8 nvfp4 nvfp4_awq}
mkdir -p models $L/results

docker image inspect $IMG >/dev/null 2>&1 || docker build -t $IMG --build-arg BASE="$VLLM_IMAGE" $L

# Run as you (not root) so models/ stays yours; caches go to /tmp inside the container.
# usage: run IMAGE [docker options] -- [command args]
run() {
  local image=$1; shift
  local opts=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do opts+=("$1"); shift; done
  shift
  docker run --rm --gpus all --ipc=host --name "bi-l17-$$" --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HOME=/hf -v "$HF":/hf -v "$PWD":/work -w /work "${opts[@]}" "$image" "$@"
}

for f in $FORMATS; do
  name=$(echo "$f" | tr a-z A-Z | sed 's/_AWQ/-AWQ/')
  out=models/Qwen3-8B-$name-modelopt
  if [ -f "$out/config.json" ]; then echo "== $out exists, skipping quantization"; continue; fi
  echo "== quantize $f -> $out"
  run $IMG --entrypoint python3 -- $L/quantize.py --qformat "$f" --out "$out" --stats $L/results/quant_$f.json
done

echo "== vLLM sanity check"
run "$VLLM_IMAGE" -e HF_HUB_OFFLINE=1 --entrypoint python3 -- $L/sanity.py --model Qwen/Qwen3-8B --name BF16 --out $L/results/sanity_BF16.json
for f in $FORMATS; do
  name=$(echo "$f" | tr a-z A-Z | sed 's/_AWQ/-AWQ/')
  run "$VLLM_IMAGE" -e HF_HUB_OFFLINE=1 --entrypoint python3 -- $L/sanity.py --model models/Qwen3-8B-$name-modelopt --name "$name" --out $L/results/sanity_$name.json
done

# vLLM refuses NVFP4_AWQ (o_proj.pre_quant_scale): build a loadable copy, see README section 4
if [[ " $FORMATS " == *" nvfp4_awq "* ]] && [ -f models/Qwen3-8B-NVFP4-modelopt/config.json ]; then
  uv run -q --with safetensors $L/fold_awq.py
  run "$VLLM_IMAGE" -e HF_HUB_OFFLINE=1 --entrypoint python3 -- $L/sanity.py --model models/Qwen3-8B-NVFP4-AWQ-folded-modelopt --name NVFP4-AWQ-folded --out $L/results/sanity_NVFP4-AWQ-folded.json
fi

python3 $L/summarize.py
