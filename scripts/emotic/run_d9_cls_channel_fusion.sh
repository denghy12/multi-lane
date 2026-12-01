#!/usr/bin/env bash
set -euo pipefail

phase=${1:?usage: run_d9_cls_channel_fusion.sh smoke|formal}
case "$phase" in
    smoke) options=(--smoke) ;;
    formal) options=() ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
logs=logs/d9_cls_channel_fusion/seed1
mkdir -p "$logs"
exec > >(tee -a "$logs/$phase.log") 2>&1

for split in train val; do
    python -u -m scripts.emotic.d9_cls_channel_capture "$split" "${options[@]}"
done
python -u -m scripts.emotic.d9_cls_channel_fit val "${options[@]}"
python -u -m scripts.emotic.d9_cls_channel_capture test "${options[@]}"
python -u -m scripts.emotic.d9_cls_channel_fit test "${options[@]}"
