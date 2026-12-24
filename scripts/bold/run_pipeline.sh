#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
d=logs/bold_b5c3/seed1
mkdir -p "$d"
echo running > "$d/pipeline.status"
trap 'echo "$?" > "$d/pipeline.status"' EXIT
git rev-parse HEAD
/opt/conda/envs/ddp/bin/python -u -m scripts.bold.pipeline
