#!/bin/bash
# Lesson 38: the capstone. Serve each candidate with lesson 36's launcher (1 Spark or both), and while it is up,
# score it with eval_api.py. Speed numbers come from lesson 36 (same launcher, same models, lesson 25's client).
#   bash lessons/38-capstone/run.sh                     # 8b-tp1, moe-tp1, moe-tp2 (~40 min)
#   NOBENCH= bash lessons/38-capstone/run.sh bf16-tp2 own-tp1   # + lesson 25's speed benchmark, into results/raw
set -uo pipefail
cd "$(dirname "$0")/../.."
L=lessons/38-capstone
export CAP=$PWD/$L                 # absolute: lesson 36's script sets its own $L
mkdir -p $L/results/raw
export ONLY
hook() { python3 $CAP/eval_api.py --url http://127.0.0.1:$2 --label $1 --model "$3" --only ${ONLY:-logprobs,mmlu,gsm8k}; }
export -f hook
RAWDIR=$L/results/raw NOBENCH=${NOBENCH-1} HOOK=hook bash lessons/36-parallel-inference/serve2.sh ${@:-8b-tp1 moe-tp1 moe-tp2}
uv run -q $L/report.py
