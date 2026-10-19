#!/bin/bash
# Lesson 36: serve a model on one Spark or across both (vLLM's own multi-node launcher, no Ray), benchmark
# it with lesson 25's client at 1/8/32 users, stop it. Run on Spark-1; Spark-2 is reached over the link.
#   bash lessons/36-parallel-inference/serve2.sh                    # all configs below (~40 min)
#   bash lessons/36-parallel-inference/serve2.sh 8b-tp2 moe-tp2     # some
# Both GPUs must be idle. The repo and the models must be on both Sparks (same paths).
set -uo pipefail
cd "$(dirname "$0")/../.."
L=lessons/36-parallel-inference
PEER=${PEER:-192.168.177.2}
MASTER=192.168.177.1
IMG=${VLLM_IMAGE:-vllm-node:latest}
HF=${HF_HOME:-$HOME/.cache/huggingface}
PORT=8360
RAW=${RAWDIR:-$L/results/raw}           # lesson 38 reuses this script with its own folder and HOOK
mkdir -p $RAW $L/build
rsync -a lessons/25-serving-engines/bench.py $PEER:$PWD/lessons/25-serving-engines/ 2>/dev/null

DOCKER="docker run -d --gpus all --network host --ipc host --device /dev/infiniband --ulimit memlock=-1 \
  --cap-add IPC_LOCK --memory 70g --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e NCCL_DMABUF_ENABLE=0 \
  -e GLOO_SOCKET_IFNAME=enp1s0f1np1 -e VLLM_HOST_IP"

# bf16 and own: lesson 38 (the original weights, ~67 GiB, and our own NVFP4 export, which lives in the repo's models/)
declare -A MODEL=( [8b]=Qwen/Qwen3-8B [moe]=nvidia/Qwen3.6-35B-A3B-NVFP4 [bf16]=Qwen/Qwen3.6-35B-A3B
                   [own]=/work/models/qwen3.6-35b-a3b-own-nvfp4 [mid]=/work/models/qwen3.6-35b-a3b-mid-nvfp4 [midlm]=/work/models/qwen3.6-35b-a3b-midlm-nvfp4
                   [midlm8]=/work/models/qwen3.6-35b-a3b-midlm8-nvfp4 )

# NCCL_DMABUF_ENABLE=0 and the pause after each stop: right after a previous NCCL process exits, registering
# memory with the RDMA device via DMA-BUF can fail ("ibv_reg_mr_iova2 ... Cannot allocate memory", lesson 35).
stop() { docker rm -f bi-36-head >/dev/null 2>&1; ssh -o BatchMode=yes $PEER "docker rm -f bi-36-worker >/dev/null 2>&1"; sleep ${PAUSE:-30}; }
trap stop EXIT

run() {  # run <label>   label = <model>-<tp1|tp2|pp2>
  local label=$1 m=${1%%-*} par=${1#*-}
  local model=${MODEL[$m]}
  local common="$model --max-model-len 4096 --gpu-memory-utilization 0.45 --seed 0"
  [ -f $RAW/$label.json ] && { echo "== $label: done already"; return; }
  local attempt t0
  for attempt in 1 2 3; do   # multi-node startup sometimes dies in NCCL setup (lesson 35): retry, and record it
    stop
    echo "== $label: starting $(date +%T) (attempt $attempt)"
    case $par in
      tp1) $DOCKER=$MASTER --name bi-36-head -v $HF:/hf -v $PWD:/work -w /work $IMG \
             vllm serve $common --host 127.0.0.1 --port $PORT > /dev/null ;;
      tp2|pp2)
        local p="--tensor-parallel-size 2"; [ $par = pp2 ] && p="--pipeline-parallel-size 2"
        local multi="--nnodes 2 --master-addr $MASTER --master-port 29512"
        ssh -o BatchMode=yes $PEER "${DOCKER/-e VLLM_HOST_IP/-e VLLM_HOST_IP=$PEER} --name bi-36-worker -v $HF:/hf $IMG \
             vllm serve $common $p $multi --node-rank 1 --headless" > /dev/null
        $DOCKER=$MASTER --name bi-36-head -v $HF:/hf -v $PWD:/work -w /work $IMG \
             vllm serve $common $p $multi --node-rank 0 --host 127.0.0.1 --port $PORT > /dev/null ;;
    esac
    t0=$(date +%s)
    until curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null; do
      sleep 10
      if ! docker ps -q -f name=bi-36-head | grep -q .; then echo "   head exited"; break; fi
      [ $(( $(date +%s) - t0 )) -gt 1200 ] && { echo "   timeout"; break; }
    done
    # ready is not enough: one PP=2 start answered every request with HTTP 500. Probe with a real completion.
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && \
      curl -sf -m 120 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' \
        -d "{\"model\": \"$model\", \"prompt\": \"Hello\", \"max_tokens\": 4}" >/dev/null && break
    echo "   not serving"
    docker logs bi-36-head > $L/build/$label.head.attempt$attempt.log 2>&1
  done
  echo "$attempt" > $L/build/$label.attempts
  docker logs bi-36-head > $L/build/$label.head.log 2>&1
  ssh -o BatchMode=yes $PEER "docker logs bi-36-worker" > $L/build/$label.worker.log 2>&1
  if curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null; then
    echo "   ready after $(( $(date +%s) - t0 ))s"
    local ready=$(( $(date +%s) - t0 ))
    [ -n "${HOOK:-}" ] && $HOOK $label $PORT "$model"          # e.g. lesson 38's quality evaluation
    [ -z "${NOBENCH:-}" ] && python3 lessons/25-serving-engines/bench.py --url http://127.0.0.1:$PORT --label $label \
      --out $RAW --meta "{\"model\": \"$model\", \"parallel\": \"$par\", \"ready_s\": $ready}"
    [ -n "${NOBENCH:-}" ] && echo "{\"label\": \"$label\", \"ready_s\": $ready}" > $RAW/$label.json
    docker logs bi-36-head > $L/build/$label.head.log 2>&1
  else
    echo "   FAILED, see $L/build/$label.head.log"; tail -5 $L/build/$label.head.log
  fi
  stop
}

for c in ${@:-8b-tp1 8b-tp2 8b-pp2 moe-tp1 moe-tp2 moe-pp2}; do run $c; done
[ -z "${RAWDIR:-}" ] && uv run -q $L/report.py
