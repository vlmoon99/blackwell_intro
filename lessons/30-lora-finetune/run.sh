#!/bin/bash
# Lesson 30: the whole pipeline. Each step skips itself if its output already exists.
#   bash lessons/30-lora-finetune/run.sh            # Qwen3-8B: ~45 min train + ~10 min task eval + ~5 min merge + ~20 min harness
#   bash lessons/30-lora-finetune/run.sh --smoke    # Qwen3-0.6B plumbing check, nothing kept
set -euo pipefail
cd "$(dirname "$0")/../.."
L=lessons/30-lora-finetune
HF=${HF_HOME:-$HOME/.cache/huggingface}
docker image inspect bi-ft:local >/dev/null 2>&1 || docker build -t bi-ft:local lessons/29-finetune-memory
dock() {  # dock IMAGE cmd...   (as you, offline HF cache, capped memory)
  local img=$1; shift
  docker run --rm --gpus all --ipc=host --memory ${BI_MEM:-70g} --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -v "$PWD":/work -v "$HF":/hf -w /work "$img" "$@"
}
[ -f models/banking77/test.json ] || uv run -q $L/prepare_data.py

if [ "${1:-}" = "--smoke" ]; then
  dock bi-ft:local python3 $L/train.py --smoke
  BI_MEM=40g dock vllm-node:latest python3 $L/eval_task.py --model Qwen/Qwen3-0.6B \
    --adapter models/lora-banking77-Qwen3-0.6B-smoke --n 200 --gpu-mem 0.15 --out /tmp/task_eval_smoke.json
  exit 0
fi

M=Qwen/Qwen3-8B; A=models/lora-banking77-Qwen3-8B
echo "== train $(date)";  [ -f $A/adapter_config.json ] || dock bi-ft:local python3 $L/train.py --model $M
echo "== task eval $(date)"; [ -f $L/results/task_eval.json ] || dock vllm-node:latest python3 $L/eval_task.py --model $M --adapter $A
echo "== merge $(date)"; [ -f models/qwen3-8b-banking77-merged/config.json ] || dock bi-ft:local python3 $L/merge.py --model $M --adapter $A
echo "== harness $(date)"
[ -f models/eval_cache/data/mmlu_test.json ] || uv run -q lessons/19-eval-harness/prepare_data.py
uv run -q lessons/19-eval-harness/eval.py --config $L/harness.json --out $L/results/harness
uv run -q $L/report.py
echo "== done $(date)"
