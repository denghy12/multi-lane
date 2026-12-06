#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
log=logs/d9_oof_cocoer_eight/seed1
mkdir -p "$log"
for suite in test_d9_full_train_oof_fit test_d9_cocoer_eight_update test_d9_cocoer_full_gate_metrics; do
    "$py" -m unittest discover -s tests -p "$suite.py" -v > "$log/$suite.log" 2>&1
done
"$py" -u -m scripts.emotic.d9_oof_cocoer_eight val --smoke > "$log/smoke.log" 2>&1
for split in val test; do
    "$py" -u -m scripts.emotic.d9_oof_cocoer_eight "$split" > "$log/$split.log" 2>&1
done
echo 'Completed eight-task OOF and text-correction replay'
