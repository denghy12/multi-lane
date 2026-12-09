#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
log=logs/d9_b_text_refine/seed1
mkdir -p "$log"
exec 9>"$log/.pipeline.lock"
flock -n 9
for suite in test_d9_b_refine_gradient test_d9_cocoer_eight_update test_d9_cocoer_eight_metrics; do
    test -s "tests/$suite.py"
    "$py" -m unittest discover -s tests -p "$suite.py" -v > "$log/$suite.log" 2>&1
done
"$py" -u -m scripts.emotic.d9_b_refine_eval val --smoke > "$log/smoke.log" 2>&1
for split in val test; do
    "$py" -u -m scripts.emotic.d9_b_refine_eval "$split" > "$log/$split.log" 2>&1
done
echo 'Completed sealed eight-task B correction comparison'
