#!/usr/bin/env bash
set -euo pipefail
phase=${1:?val or test}
[[ "$phase" == val || "$phase" == test ]]
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
dir=logs/d9_attention_transfer/seed1
mkdir -p "$dir"
pids=()
for gpu in {0..7}; do
  (
    export CUDA_VISIBLE_DEVICES=$gpu
    for source in equal90 full; do
      task=$gpu
      if [[ "$source" == full ]]; then task=$((7-gpu)); fi
      python -u -m scripts.emotic.d9_attention_eval "$phase" --source "$source" --task "$task"
    done
  ) >"$dir/eval_${phase}_gpu$gpu.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[[ "$rc" == 0 ]]
python -u -m scripts.emotic.d9_attention_eval "$phase"
