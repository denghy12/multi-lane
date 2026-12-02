#!/usr/bin/env bash
set -euo pipefail

phase=${1:?usage: run_d9_cls_linear_data.sh smoke|formal}
case "$phase" in
    smoke) options=(--smoke) ;;
    formal) options=() ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
logs=logs/d9_cls_linear_data/seed1
mkdir -p "$logs"
exec > >(tee -a "$logs/$phase.log") 2>&1

capture_splits() {
    local source=$1 device=$2
    shift 2
    for split in "$@"; do
        CUDA_VISIBLE_DEVICES="$device" python -u -m scripts.emotic.d9_cls_linear_capture "$source" "$split" "${options[@]}" || return
    done
}

capture_both() {
    local equal_pid full_pid failure=0
    capture_splits equal90 "${EMOTIC_LINEAR_EQUAL_GPU:-0}" "$@" &
    equal_pid=$!
    capture_splits full "${EMOTIC_LINEAR_FULL_GPU:-1}" "$@" &
    full_pid=$!
    wait "$equal_pid" || failure=1
    wait "$full_pid" || failure=1
    return "$failure"
}

capture_both train val
python -u -m scripts.emotic.d9_cls_linear_fit val "${options[@]}"
capture_both test
python -u -m scripts.emotic.d9_cls_linear_fit test "${options[@]}"
