#!/bin/bash
# Lesson 21: convert Qwen3-8B to EXL3 with exllamav3 (image: lessons/21-shootout/exl3/Dockerfile).
#   bash lessons/21-shootout/convert_exl3.sh            # 4.0 and 4.5 bits per weight
#   bash lessons/21-shootout/convert_exl3.sh 3.0        # any other rate
# lm_head stays 16-bit (-hb 16), like every other checkpoint in the shootout.
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=${EXL3_IMAGE:-bi-exl3:local}
docker image inspect $IMG >/dev/null 2>&1 || docker build -t $IMG lessons/21-shootout/exl3
HF=${HF_HOME:-$HOME/.cache/huggingface}
SNAP=$(ls -d $HF/hub/models--Qwen--Qwen3-8B/snapshots/* | head -1)
mkdir -p models lessons/21-shootout/results
for b in ${@:-4.0 4.5}; do
  out=models/qwen3-8b-exl3-${b}bpw
  if [ -f $out/config.json ]; then echo "== $out exists"; continue; fi
  echo "== EXL3 $b bpw -> $out $(date)"
  t0=$(date +%s)
  docker run --rm --name bi-exl3-convert --gpus all --ipc=host --memory ${BI_MEM:-70g} \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD":/work -v "$HF":/hf -w /work $IMG \
    python3 -m exllamav3.conversion.convert_model -i /hf/${SNAP#$HF/} -o $out -w models/exl3_work/$b -b $b -hb 16
  echo "{\"bits\": $b, \"convert s\": $(( $(date +%s) - t0 )), \"size on disk GB\": $(du -sb --apparent-size $out/*.safetensors | awk '{s+=$1} END {printf "%.2f", s/1e9}')}" \
    > lessons/21-shootout/results/convert_exl3_${b}.json
  rm -rf models/exl3_work/$b
done
