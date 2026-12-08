#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
phase=${1:?pass smoke or formal}
case "$phase" in smoke|formal) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python=${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}
logdir=logs/d9_person_oof/seed1
mkdir -p "$logdir"
pids=()
for task in {0..7}; do
    "$python" -u -m scripts.emotic.d9_person_oof_fit "$phase" "$task" >"$logdir/${phase}_task${task}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then
    tail -n 12 "$logdir/${phase}_task"*.log >&2
    exit 1
fi
for split in val test; do
    "$python" -u -m scripts.emotic.d9_person_oof_eval "$phase" "$split"
done
