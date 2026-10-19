#!/bin/bash
# Lesson 32, everything: data, two training runs, export, evaluation. ~2.5 h on one GB10 (estimate, see README).
# Run on the machine that has lesson 19's eval cache (models/eval_cache with the BF16 reference) and the
# lesson 18 checkpoint models/qwen3-8b-nvfp4 (the baseline), or the harness re-measures them (+15 min).
set -uo pipefail
cd "$(dirname "$0")/../.."
L=lessons/32-qat-distillation
UV="uv run -q --with transformers --with safetensors"
$UV $L/data.py
for mode in qat distill; do
  [ -f models/qwen3-8b-$mode-merged/config.json ] || $UV $L/qat.py --mode $mode --steps ${STEPS:-200} || echo "== $mode FAILED"
done
bash $L/quantize.sh models/qwen3-8b-qat-merged models/qwen3-8b-distill-merged || echo "== QUANT FAILED"
uv run -q lessons/19-eval-harness/eval.py --config $L/eval.json --out $L/results/eval
uv run -q $L/report.py
