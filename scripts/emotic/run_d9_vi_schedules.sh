#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_vi_schedules/seed1
mkdir -p "$log"
exec 9>"$log/lock"
flock -n 9
trap 'echo "$?" > "$log/exit.status"' EXIT
echo running > "$log/exit.status"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
py=${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}
git rev-parse HEAD
date
for test in test_d9_vi_repair test_d9_b_refine_gradient test_d9_vi_schedules; do
    "$py" -m unittest discover -s tests -p "$test.py" -v > "$log/$test.log" 2>&1
done
for phase in check fit val test; do
    echo "$(date) $phase"
    pids=()
    for schedule in b10c4 b6c5 b8c6; do
        n=3
        if [[ "$schedule" == b8c6 ]]; then n=2; fi
        "$py" -u -m scripts.emotic.d9_vi_schedules "$schedule" "$phase" --workers "$n" > "$log/$schedule.$phase.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status )); then exit 1; fi
done
date
