#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

phase=${1:-}
case "$phase" in
    smoke) mode=(--smoke) ;;
    formal) mode=() ;;
    *) echo "Usage: $0 {smoke|formal}" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
log_dir=logs/d9_cls_gate_eight/seed1
mkdir -p "$log_dir"

capture() {
    python -u -m scripts.emotic.d9_cls_gate_eight_capture "$@" "${mode[@]}"
}
evaluate() {
    python -u -m scripts.emotic.d9_cls_gate_eight_eval "$@" "${mode[@]}"
}

evaluate fit --task 0
pending=()
wait_for_fits() {
    local pid status=0
    for pid in "${pending[@]}"; do
        wait "$pid" || status=1
    done
    pending=()
    return "$status"
}

for task in 1 2 3 4 5 6 7; do
    capture train --task "$task"
    evaluate fit --task "$task" >"$log_dir/${phase}_task${task}.log" 2>&1 &
    pending+=("$!")
    if (( ${#pending[@]} == 4 )); then
        wait_for_fits
    fi
done
capture val
wait_for_fits
evaluate val
capture test
evaluate test
