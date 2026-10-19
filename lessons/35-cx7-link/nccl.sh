#!/bin/bash
# Lesson 35 · Step 2: NCCL between the two GPUs over the CX7 link. Run on Spark-1 (rank 0); it starts
# rank 1 on Spark-2 over ssh. Both GPUs must be idle. ~10 min for the three transports.
#   bash lessons/35-cx7-link/nccl.sh                 # ib2 (both rails), ib1 (one rail), socket (TCP)
#   bash lessons/35-cx7-link/nccl.sh ib2             # just one
# The repo must be at the same path on both Sparks (rsync it first).
set -uo pipefail
cd "$(dirname "$0")/../.."
PEER=${PEER:-192.168.177.2}         # Spark-2, reached over rail A
MASTER=192.168.177.1                # Spark-1 on rail A
IMG=${VLLM_IMAGE:-vllm-node:latest}
L=lessons/35-cx7-link
rsync -a $L/ $PEER:$PWD/$L/ --exclude results

# docker options for RDMA without root: host network, the InfiniBand devices, unlimited locked memory
DOCKER_RDMA="--network host --ipc host --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK"

run() {  # run <label> <env...>
  local label=$1; shift
  local env=(-e MASTER_ADDR=$MASTER -e MASTER_PORT=29511 -e WORLD_SIZE=2 -e NCCL_DEBUG=INFO
             -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e LABEL=$label "$@")
  local cmd="docker run --rm --name bi-35-$label --gpus all $DOCKER_RDMA --memory 70g --user $(id -u):$(id -g) \
    -e HOME=/tmp ${env[*]} -v $PWD:/work -w /work $IMG python3 $L/nccl_bench.py"
  echo "== $label"
  ssh -o BatchMode=yes $PEER "cd $PWD && ${cmd/docker run/docker run -e RANK=1}" > $L/results/raw/$label.rank1.log 2>&1 &
  ${cmd/docker run/docker run -e RANK=0} > $L/results/raw/$label.rank0.log 2>&1
  wait
  grep -E "NET/IB|NET/Socket|Using network|GDR|GPU Direct|Channel 00" $L/results/raw/$label.rank0.log | sort -u | head -8
}

mkdir -p $L/results/raw
for t in ${@:-ib2 ib1 socket}; do
  case $t in
    ib2)    run ib2 -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 ;;
    ib1)    run ib1 -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f1 ;;
    socket) run socket -e NCCL_IB_DISABLE=1 ;;
    # workarounds for "ibv_reg_mr_iova2 failed: Cannot allocate memory" (DMA-BUF registration), see README
    ib2-nodmabuf) run ib2-nodmabuf -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 -e NCCL_DMABUF_ENABLE=0 ;;
    ib2-nocumem)  run ib2-nocumem  -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 -e NCCL_CUMEM_ENABLE=0 ;;
  esac
done
uv run -q $L/parse_nccl.py
