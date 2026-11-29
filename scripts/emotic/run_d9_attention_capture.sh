#!/usr/bin/env bash
set -euo pipefail
phase=${1:?use smoke, trainval or test}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
dir=logs/d9_attention_transfer/seed1
mkdir -p "$dir"
if [[ "$phase" == smoke ]]; then
  python -u -m scripts.emotic.d9_attention_capture equal90 train 7 --smoke
elif [[ "$phase" == trainval || "$phase" == test ]]; then
  pids=()
  for gpu in {0..7}; do
    (
      export CUDA_VISIBLE_DEVICES=$gpu
      if [[ "$phase" == trainval ]]; then
        python -u -m scripts.emotic.d9_attention_capture equal90 train "$gpu"
        python -u -m scripts.emotic.d9_attention_capture equal90 val "$gpu"
        python -u -m scripts.emotic.d9_attention_capture full val "$((7-gpu))"
      else
        python -u -m scripts.emotic.d9_attention_capture full test "$gpu"
        python -u -m scripts.emotic.d9_attention_capture equal90 test "$((7-gpu))"
      fi
    ) >"$dir/capture_${phase}_gpu$gpu.log" 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  exit "$rc"
else
  exit 2
fi
