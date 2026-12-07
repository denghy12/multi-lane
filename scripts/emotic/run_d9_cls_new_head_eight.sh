#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/../.."
phase=${1:?use smoke or formal}
case "$phase" in smoke|formal) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
logdir=logs/d9_cls_new_head_eight/seed1
mkdir -p "$logdir"
pids=()
for task in {0..7}; do
    python -u -m scripts.emotic.d9_cls_new_head_eight "$phase" fit --task "$task" >"$logdir/${phase}_task${task}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then tail -n 4 "$logdir/${phase}_"task*.log; exit "$status"; fi
for split in val test; do
    python -u -m scripts.emotic.d9_cls_new_head_eight "$phase" "$split"
done
