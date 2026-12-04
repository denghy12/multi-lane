#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
log=logs/d9_residual_teacher/seed1
mkdir -p "$log"
"$py" -m unittest discover -s tests -p 'test_d9_residual*.py' -v > "$log/tests.log" 2>&1
for mode in smoke formal; do
    "$py" -u -m scripts.emotic.d9_residual_run "$mode" "$@" > "$log/$mode.log" 2>&1
done
