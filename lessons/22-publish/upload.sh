#!/bin/bash
# Lesson 22: publish a checkpoint to the Hugging Face Hub.
#   bash lessons/22-publish/upload.sh own-mixed <your-hf-user>          # dry run: prints what it would do
#   bash lessons/22-publish/upload.sh own-mixed <your-hf-user> --yes    # really uploads (public repo)
# Needs `hf auth login` once (a write token from https://huggingface.co/settings/tokens).
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?checkpoint name, e.g. own-mixed}
user=${2:?your Hugging Face user or org}
dir=models/qwen3-8b-$name
repo=$user/Qwen3-8B-$( [ "$name" = own-mixed ] && echo NVFP4-FP8-mixed || echo NVFP4-imatrix )
[ -f $dir/README.md ] || uv run -q lessons/22-publish/make_card.py $name >/dev/null
echo "checkpoint: $dir ($(du -sh $dir | cut -f1))"
echo "files:      $(ls $dir | tr '\n' ' ')"
echo "repo:       https://huggingface.co/$repo"
if [ "${3:-}" != "--yes" ]; then
  echo
  echo "dry run. To publish, check the model card ($dir/README.md), then run:"
  echo "  hf repo create $repo --repo-type model"
  echo "  hf upload $repo $dir . --commit-message 'NVFP4 quantization of Qwen3-8B (blackwell_intro lesson 20)'"
  echo "or re-run this script with --yes"
  exit 0
fi
hf repo create $repo --repo-type model --exist-ok
hf upload $repo $dir . --commit-message "NVFP4 quantization of Qwen3-8B (blackwell_intro lesson 20)"
