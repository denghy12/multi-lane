#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode="${1:?usage: bash scripts/emotic/run_d9_fold_count_eight.sh smoke|formal}"
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
exec "$python" -u -m scripts.emotic.d9_fold_count_eight run --mode "$mode" --concurrency "${D9_FOLD_CONCURRENCY:-3}"
