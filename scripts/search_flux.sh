#!/usr/bin/env bash
# Multi-GPU FLUX reference search: one shard per GPU, sharded by prompt.
# Usage:
#   scripts/search_flux.sh                                   # all 8 GPUs
#   GPUS="0 1 2 3" scripts/search_flux.sh                    # a subset
#   GPUS="0" scripts/search_flux.sh --set max_prompts=1 --set 'budgets=[7,9]'   # smoke
# Resumable: finished (prompt, budget) cells are skipped on relaunch.
set -e
cd "$(dirname "$0")/.."
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
CFG=${CFG:-configs/flux/search.yaml}
read -ra ARR <<< "$GPUS"
N=${#ARR[@]}
mkdir -p logs
i=0
pids=()
for g in "${ARR[@]}"; do
  CUDA_VISIBLE_DEVICES=$g python -u search/run_search.py --config "$CFG" \
    --shard $i --num-shards $N "$@" > "logs/search_flux_shard$i.log" 2>&1 &
  pids+=($!)
  i=$((i+1))
done
echo "launched $N shards (logs/search_flux_shard*.log)"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[ "$fail" -eq 0 ] || { echo "some shards failed — check logs/search_flux_shard*.log" >&2; exit 1; }
echo "all $N shards finished"
