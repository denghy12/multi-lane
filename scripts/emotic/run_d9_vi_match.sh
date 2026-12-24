#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_vi_match/seed1
out=output/d9_vi_match/seed1
mkdir -p "$log" "$out"
exec 9>"$log/lock"
flock -n 9
trap 'echo "$?" > "$log/exit.status"' EXIT
echo running > "$log/exit.status"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
py=${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}
git rev-parse HEAD
date
for test in test_d9_vi_match test_d9_vi_step test_d9_vi_schedules test_d9_b_refine_gradient; do
    "$py" -m unittest discover -s tests -p "$test.py" -v > "$log/$test.log" 2>&1
done
for phase in smoke fit val seal test; do
    if [[ -f "$out/selection.json" && "$phase" != test ]]; then continue; fi
    echo "$(date) $phase"
    "$py" -u -m scripts.emotic.d9_vi_match "$phase" --workers "${MATCH_WORKERS:-10}" > "$log/$phase.log" 2>&1
done
date
