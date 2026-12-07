#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
phase=${1:?use smoke or formal}
case "$phase" in smoke|formal) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
variant=${2:-equal}
case "$variant" in
    equal) logdir=logs/d9_unrestricted_equal_gate/seed1 ;;
    full_one) logdir=logs/d9_full_one_gate/seed1 ;;
    *) echo "Unknown gate variant: $variant" >&2; exit 2 ;;
esac
mkdir -p "$logdir"
pids=()
for task in {0..7}; do
    python -u -m scripts.emotic.d9_unrestricted_equal_gate "$phase" fit --variant "$variant" --task "$task" >"$logdir/${phase}_task${task}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then tail -n 5 "$logdir/${phase}_"task*.log; exit "$status"; fi
for split in val test; do
    python -u -m scripts.emotic.d9_unrestricted_equal_gate "$phase" "$split" --variant "$variant"
done
