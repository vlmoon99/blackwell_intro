#!/bin/bash
# Lesson 37: one Spark vs two for training. Run on Spark-1 with both GPUs idle; Spark-2 is driven over ssh.
#   bash lessons/37-distributed-training/run.sh            # tiny GPT (base, large) x (1, DDP, FSDP) + LoRA 8B (1, DDP)
#   bash lessons/37-distributed-training/run.sh gpt        # only the tiny GPT part
# ~25 min. The repo, models/tinystories (lesson 28) and models/banking77 (lesson 30) must be on both Sparks.
set -uo pipefail
cd "$(dirname "$0")/../.."
L=lessons/37-distributed-training
PEER=${PEER:-192.168.177.2}
MASTER=192.168.177.1
HF=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p $L/results/raw $L/build
rsync -a $L lessons/28-tiny-gpt lessons/30-lora-finetune $PEER:$PWD/lessons/ --exclude results
rsync -a models/tinystories $PEER:$PWD/models/
# NCCL_DMABUF_ENABLE=0 + a pause between runs: see lesson 35 ("ibv_reg_mr_iova2 ... Cannot allocate memory")
NCCL_ENV="NCCL_IB_DISABLE=0 NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 NCCL_SOCKET_IFNAME=enp1s0f1np1 GLOO_SOCKET_IFNAME=enp1s0f1np1 NCCL_DMABUF_ENABLE=0"
UV_LOCAL=$(command -v uv || echo $HOME/.local/bin/uv)

done_() { [ -f $L/results/raw/$1.json ] && { echo "   done already"; return 0; }; sleep 30; return 1; }

two_hosts() {  # two_hosts <label> <script args...> : torchrun on both Sparks (host Python, the repo's uv env)
  local label=$1; shift
  local tr="torchrun --nnodes 2 --nproc-per-node 1 --master-addr $MASTER --master-port 29530"
  ssh -o BatchMode=yes $PEER "cd $PWD && env $NCCL_ENV \$HOME/.local/bin/uv run -q $tr --node-rank 1 $*" \
    > $L/build/$label.rank1.log 2>&1 &
  env $NCCL_ENV $UV_LOCAL run -q $tr --node-rank 0 "$@" > $L/build/$label.rank0.log 2>&1
  wait
  tail -1 $L/build/$label.rank0.log
}

two_containers() {  # same, inside the bi-ft image (peft + transformers), for the LoRA run
  local label=$1; shift
  local d="docker run --rm --name bi-37 --gpus all --network host --ipc host --device /dev/infiniband \
    --ulimit memlock=-1 --cap-add IPC_LOCK --memory 70g --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HOME=/hf \
    -e HF_HUB_OFFLINE=1 -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 \
    -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e GLOO_SOCKET_IFNAME=enp1s0f1np1 -e NCCL_DMABUF_ENABLE=0 -v $HF:/hf -v $PWD:/work -w /work bi-ft:local"
  local tr="torchrun --nnodes 2 --nproc-per-node 1 --master-addr $MASTER --master-port 29531"
  ssh -o BatchMode=yes $PEER "cd $PWD && $d $tr --node-rank 1 $*" > $L/build/$label.rank1.log 2>&1 &
  $d $tr --node-rank 0 "$@" > $L/build/$label.rank0.log 2>&1
  wait
  tail -1 $L/build/$label.rank0.log
}

if [ "${1:-all}" != lora ]; then
  for size in base large; do
    echo "== gpt $size: 1 Spark"
    [ -f $L/results/raw/gpt-$size-single-1.json ] || $UV_LOCAL run -q $L/dist_gpt.py --size $size > $L/build/gpt-$size-single.log 2>&1; tail -1 $L/build/gpt-$size-single.log
    echo "== gpt $size: 2 Sparks, DDP"; done_ gpt-$size-ddp-2 || two_hosts gpt-$size-ddp $L/dist_gpt.py --size $size --mode ddp
    echo "== gpt $size: 2 Sparks, FSDP"; done_ gpt-$size-fsdp-2 || two_hosts gpt-$size-fsdp $L/dist_gpt.py --size $size --mode fsdp
  done
fi
if [ "${1:-all}" != gpt ]; then
  echo "== LoRA Qwen3-8B: 1 Spark"
  [ -f $L/results/raw/lora-8b-1.json ] || docker run --rm --name bi-37 --gpus all --ipc host --memory 70g --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -v $HF:/hf -v $PWD:/work -w /work bi-ft:local \
    python3 $L/dist_lora.py > $L/build/lora-single.log 2>&1; tail -1 $L/build/lora-single.log
  echo "== LoRA Qwen3-8B: 2 Sparks, DDP"; done_ lora-8b-2 || two_containers lora-ddp $L/dist_lora.py
fi
$UV_LOCAL run -q $L/report.py
