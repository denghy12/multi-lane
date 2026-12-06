#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
log=logs/d9_cocoer_full_gate/seed1
mkdir -p "$log"
"$py" -m unittest discover -s tests -p 'test_d9_cocoer_full_gate*.py' -v > "$log/tests.log" 2>&1
"$py" -m unittest discover -s tests -p 'test_d9_cocoer_eight_metrics.py' -v >> "$log/tests.log" 2>&1
"$py" -u -m scripts.emotic.d9_cocoer_full_gate val --smoke > "$log/smoke.log" 2>&1
for split in val test; do
    "$py" -u -m scripts.emotic.d9_cocoer_full_gate "$split" > "$log/$split.log" 2>&1
done
echo 'Eight-task factorial evaluation completed'
