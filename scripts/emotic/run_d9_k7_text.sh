#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
log=logs/d9_k7_text/seed1
mkdir -p "$log"
exec 9>"$log/.lock"
flock -n 9
"$py" -m unittest discover -s tests -p test_d9_b_refine_gradient.py -v >"$log/gradient.log" 2>&1
"$py" -u -m scripts.emotic.d9_k7_text val --smoke >"$log/smoke.log" 2>&1
for split in val test; do
    "$py" -u -m scripts.emotic.d9_k7_text "$split" >"$log/$split.log" 2>&1
done
echo 'Completed seven-fold eight-stage text correction evaluation'
