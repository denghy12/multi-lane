#!/usr/bin/env bash
# Run after the corresponding branch-only Task 0 checkpoint is complete.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
phase="${1:?supply smoke or formal}"
case "$phase" in smoke|formal) ;; *) exit 2 ;; esac
base="output/d9_prob_channel/seed1/$phase"
log=logs/d9_prob_channel/seed1
mkdir -p "$log"
"$py" -u -m scripts.emotic.d9_prob_channel_capture --branches "$base/branches" --output "$base/capture" \
    --splits train --batch-size 32 --workers 2 > "$log/capture_$phase.log" 2>&1
"$py" -u -m scripts.emotic.d9_prob_channel --mode "$phase" --capture-dir "$base/capture" \
    --out "$base/selection" > "$log/selection_$phase.log" 2>&1
