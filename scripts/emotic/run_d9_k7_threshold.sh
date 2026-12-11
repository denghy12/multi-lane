#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
log=logs/d9_k7_threshold/seed1
mkdir -p "$log"
exec 9>"$log/.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONHASHSEED=1 CUDA_VISIBLE_DEVICES=
"$py" -m unittest discover -s tests -p test_d9_b_refine_gradient.py -v >"$log/gradient.log" 2>&1
"$py" -u -m scripts.emotic.d9_k7_threshold val --smoke >"$log/smoke.log" 2>&1
for split in val test; do
    "$py" -u -m scripts.emotic.d9_k7_threshold "$split" >"$log/$split.log" 2>&1
done
echo "Seven-fold equal-weight threshold search complete"
