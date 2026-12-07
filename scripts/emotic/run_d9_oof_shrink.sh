#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
phase=${1:?use smoke or formal}
case "$phase" in smoke|formal) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python=${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}
logdir=logs/d9_oof_shrink/seed1
mkdir -p "$logdir"
train_tasks() {
    local task pid status=0
    local -a children=()
    for task in "$@"; do
        "$python" -u -m scripts.emotic.d9_oof_shrink_fit "$phase" "$task" >"$logdir/${phase}_task${task}.log" 2>&1 &
        children+=("$!")
    done
    for pid in "${children[@]}"; do wait "$pid" || status=1; done
    if ((status)); then tail -n 10 "$logdir/${phase}_task"*.log; return 1; fi
}
evaluate() { "$python" -u -m scripts.emotic.d9_oof_shrink_eval "$phase" "$1" "$2"; }
train_tasks 0 6
evaluate pilot val
"$python" -u -m scripts.emotic.d9_oof_shrink_select "$phase"
train_tasks 1 2 3 4 5 7
evaluate eight val
evaluate eight test
evaluate pilot test
