#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mode=${1:-}
case "$mode" in
    smoke) draws=12 ;;
    formal) draws=400 ;;
    *) echo "Usage: $0 {smoke|formal}" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
source_dir="../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/$mode"
task0_dir="../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/$mode"
out="output/d9_viewclip_eight/seed1/$mode"
logs="logs/d9_viewclip_eight/seed1"
mkdir -p "$out" "$logs"
capture() {
    python -u -m scripts.emotic.d9_viewclip_capture --mode "$mode" --source "$source_dir" \
        --task0-source "$task0_dir/train.npz" --split "$1" --out "$out/${1}_clip.npz"
}
run_stage() {
    python -u -m scripts.emotic.d9_viewclip_eight_run "$@" --mode "$mode" --source "$source_dir" \
        --task0-source "$task0_dir" --clip-dir "$out" --out "$out"
}
capture train
# Fit up to two independent tasks concurrently. Per-task logs preserve tracebacks on failure.
for first in 0 2 4 6; do
    second=$((first + 1))
    run_stage fit --task "$first" >"$logs/${mode}_fit_task${first}.log" 2>&1 &
    pid1=$!
    run_stage fit --task "$second" >"$logs/${mode}_fit_task${second}.log" 2>&1 &
    pid2=$!
    status=0
    wait "$pid1" || status=1
    wait "$pid2" || status=1
    if ((status)); then
        tail -n 16 "$logs/${mode}_fit_task${first}.log" "$logs/${mode}_fit_task${second}.log" >&2
        exit "$status"
    fi
done
capture val
run_stage val
capture test
run_stage test
python -u -m scripts.emotic.d9_viewclip_replay --source "$source_dir" --out "$out" --draws "$draws"
