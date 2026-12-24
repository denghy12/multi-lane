#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PATH=/opt/conda/envs/ddp/bin:$PATH PYTHONHASHSEED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p logs/bold_all/seed1
py=python
if [ "$1" = dictionary ]; then py=/opt/conda/envs/cocoer-preprocess/bin/python; fi
exec "$py" -u -m "scripts.bold.all.$@"
