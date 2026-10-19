#!/bin/bash
# Lesson 25: start each serving engine with Qwen3-8B, benchmark it with bench.py, stop it. One at a time.
#   bash lessons/25-serving-engines/run.sh                       # everything below
#   bash lessons/25-serving-engines/run.sh vllm:nvfp4 llamacpp:q4_k_m   # a selection
#   PLAN=1 bash lessons/25-serving-engines/run.sh                # print the plan, start nothing
# Servers listen on 127.0.0.1 only. Images (see README section 2):
VLLM_IMAGE=${VLLM_IMAGE:-vllm-node:latest}
SGLANG_IMAGE=${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.22-cu130-runtime}
TRTLLM_IMAGE=${TRTLLM_IMAGE:-nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc0}
LLAMACPP_IMAGE=${LLAMACPP_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}
PORT=${PORT:-8250}
MEM_FRACTION=0.45          # share of the 128 GB each engine may take (weights + KV cache)
set -uo pipefail
cd "$(dirname "$0")/../.."
L=lessons/25-serving-engines
HF=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p $L/build $L/results/raw

# engine:format -> model (HF id, or GGUF file inside the HF cache)
declare -A MODEL=(
  [vllm:bf16]=Qwen/Qwen3-8B [vllm:fp8]=Qwen/Qwen3-8B-FP8 [vllm:nvfp4]=nvidia/Qwen3-8B-NVFP4
  [sglang:bf16]=Qwen/Qwen3-8B [sglang:fp8]=Qwen/Qwen3-8B-FP8 [sglang:nvfp4]=nvidia/Qwen3-8B-NVFP4
  [trtllm:bf16]=Qwen/Qwen3-8B [trtllm:fp8]=Qwen/Qwen3-8B-FP8 [trtllm:nvfp4]=nvidia/Qwen3-8B-NVFP4
  [llamacpp:q8_0]=Qwen3-8B-Q8_0.gguf [llamacpp:q4_k_m]=Qwen3-8B-Q4_K_M.gguf
)
ORDER="vllm:bf16 vllm:fp8 vllm:nvfp4 sglang:bf16 sglang:fp8 sglang:nvfp4 trtllm:bf16 trtllm:fp8 trtllm:nvfp4 llamacpp:q8_0 llamacpp:q4_k_m"

gguf_path() {   # path of a GGUF file inside the container's /hf mount
  local f=$(ls $HF/hub/models--Qwen--Qwen3-8B-GGUF/snapshots/*/$1 2>/dev/null | head -1)
  [ -n "$f" ] && echo /hf/${f#$HF/}
}

start() {   # $1 engine, $2 model, $3 container name
  local base=(docker run -d --name $3 --gpus all --ipc=host --network host --memory 70g
              -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -v "$HF":/hf -v "$PWD/$L/build":/build)
  case $1 in
    vllm)   "${base[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp $VLLM_IMAGE \
              vllm serve $2 --host 127.0.0.1 --port $PORT --gpu-memory-utilization $MEM_FRACTION --max-model-len 4096 ;;
    sglang) "${base[@]}" $SGLANG_IMAGE \
              python3 -m sglang.launch_server --model-path $2 --host 127.0.0.1 --port $PORT \
              --mem-fraction-static $MEM_FRACTION --context-length 4096 ;;
    # KV cache = 35% of the memory that is free after loading the weights (~16 + ~35 GB in all)
    trtllm) "${base[@]}" $TRTLLM_IMAGE \
              trtllm-serve $2 --host 127.0.0.1 --port $PORT --backend pytorch --max_seq_len 4096 \
              --max_batch_size 64 --kv_cache_free_gpu_memory_fraction 0.35 ;;
    llamacpp) "${base[@]}" $LLAMACPP_IMAGE \
              -m $2 --host 127.0.0.1 --port $PORT -ngl 999 -c 32768 --parallel 32 -fa on ;;
  esac
}

for job in ${@:-$ORDER}; do
  engine=${job%%:*}; fmt=${job#*:}; model=${MODEL[$job]:-}
  [ -z "$model" ] && { echo "unknown job $job"; continue; }
  [ $engine = llamacpp ] && { model=$(gguf_path $model) || true; [ -z "$model" ] && { echo "== $job: GGUF not downloaded"; continue; }; }
  label=$engine-$fmt
  if [ -n "${PLAN:-}" ]; then echo "would run $label: $model on 127.0.0.1:$PORT"; continue; fi
  [ -f $L/results/raw/$label.json ] && { echo "== $label: done already"; continue; }
  name=bi-25-$label
  echo "== $label: starting ($model) $(date +%T)"
  t0=$(date +%s)
  docker rm -f $name > /dev/null 2>&1   # a leftover from an interrupted run
  start $engine $model $name > /dev/null || { echo "== $label: FAILED to start"; continue; }
  until curl -sf http://127.0.0.1:$PORT/health > /dev/null && curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null; do
    sleep 5
    if ! docker ps -q -f name=^/$name$ | grep -q .; then echo "== $label: container exited"; break; fi
    if [ $(( $(date +%s) - t0 )) -gt 1500 ]; then echo "== $label: not ready after 25 min"; break; fi
  done
  ready=$(( $(date +%s) - t0 ))
  if curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null; then
    echo "   ready after ${ready}s"
    python3 $L/bench.py --url http://127.0.0.1:$PORT --label $label --out $L/results/raw \
      --meta "{\"engine\": \"$engine\", \"format\": \"$fmt\", \"startup s\": $ready}" || echo "== $label: bench FAILED"
  fi
  docker logs $name > $L/build/$label.log 2>&1
  docker stop -t 30 $name > /dev/null 2>&1
  docker rm $name > /dev/null 2>&1
done
${UV:-$(command -v uv || echo $HOME/.local/bin/uv)} run -q $L/report.py
