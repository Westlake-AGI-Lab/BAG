#!/usr/bin/env bash
# Multi-GPU batch generation with the trained Qwen-Image gate, sharded by prompt.
# Usage:
#   B=15 scripts/generate_qwen.sh                 # budget 15 on all 8 GPUs
#   B=9 GPUS="0 1" scripts/generate_qwen.sh
# For latency numbers, run single-process instead (concurrent shards distort timing):
#   CUDA_VISIBLE_DEVICES=0 python inference/generate.py --config configs/qwen/inference.yaml --budget 15
set -e
cd "$(dirname "$0")/.."
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
CFG=${CFG:-configs/qwen/inference.yaml}
B=${B:-15}
read -ra ARR <<< "$GPUS"
N=${#ARR[@]}
mkdir -p logs
i=0
pids=()
for g in "${ARR[@]}"; do
  CUDA_VISIBLE_DEVICES=$g python -u inference/generate.py --config "$CFG" --budget "$B" \
    --shard $i --num-shards $N "$@" > "logs/generate_qwen_b${B}_shard$i.log" 2>&1 &
  pids+=($!)
  i=$((i+1))
done
echo "launched $N shards (logs/generate_qwen_b${B}_shard*.log)"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[ "$fail" -eq 0 ] || { echo "some shards failed — check logs/generate_qwen_b${B}_shard*.log" >&2; exit 1; }
echo "all $N shards finished"
