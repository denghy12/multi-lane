#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PATH=/opt/conda/envs/ddp/bin:$PATH PYTHONHASHSEED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p logs/bold_all/seed1
exec python -u -m "scripts.bold.all.$@"
