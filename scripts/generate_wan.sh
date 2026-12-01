#!/usr/bin/env bash
# Multi-GPU batch generation with the trained Wan gate, sharded by prompt.
# Usage: B=15 GPUS="0 1 2 3" scripts/generate_wan.sh
# For latency numbers, run single-process (concurrent shards distort timing).
set -e
cd "$(dirname "$0")/.."
GPUS=${GPUS:-"0 1 2 3"}
CFG=${CFG:-configs/wan/inference.yaml}
B=${B:-15}
read -ra ARR <<< "$GPUS"
N=${#ARR[@]}
mkdir -p logs
i=0
pids=()
for g in "${ARR[@]}"; do
  CUDA_VISIBLE_DEVICES=$g python -u inference/generate.py --config "$CFG" --budget "$B" \
    --shard $i --num-shards $N "$@" > "logs/generate_wan_b${B}_shard$i.log" 2>&1 &
  pids+=($!)
  i=$((i+1))
done
echo "launched $N shards (logs/generate_wan_b${B}_shard*.log)"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[ "$fail" -eq 0 ] || { echo "some shards failed — check logs/generate_wan_b${B}_shard*.log" >&2; exit 1; }
echo "all $N shards finished"
