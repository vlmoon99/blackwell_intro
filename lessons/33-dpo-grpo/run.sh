#!/bin/bash
# Lesson 33: DPO (Qwen3-1.7B) then GRPO (Qwen3-0.6B), each in the bi-ft image from lesson 29.
#   bash lessons/33-dpo-grpo/run.sh            # ~21 min DPO + ~61 min GRPO on an idle GB10 (measured)
#   bash lessons/33-dpo-grpo/run.sh --smoke    # plumbing check, ~3 min
set -euo pipefail
cd "$(dirname "$0")/../.."
L=lessons/33-dpo-grpo
HF=${HF_HOME:-$HOME/.cache/huggingface}
docker image inspect bi-ft:local >/dev/null 2>&1 || docker build -t bi-ft:local lessons/29-finetune-memory
[ -f models/rl_data/gsm8k_train.json ] || uv run -q $L/prepare_data.py
[ -f models/eval_cache/data/gsm8k_test.json ] || uv run -q lessons/19-eval-harness/prepare_data.py
dock() {
  docker run --rm --name bi-33 --gpus all --ipc=host --memory ${BI_MEM:-70g} --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -v "$PWD":/work -v "$HF":/hf -w /work bi-ft:local "$@"
}
echo "== DPO $(date)";  dock python3 $L/dpo.py "$@"
echo "== GRPO $(date)"; dock python3 $L/grpo.py "$@"
echo "== done $(date)"
