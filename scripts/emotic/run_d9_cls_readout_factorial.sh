#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

phase=${1:-}
case "$phase" in
    smoke) flags=(--smoke) ;;
    formal) flags=() ;;
    *) echo "Usage: $0 {smoke|formal}" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
logs=logs/d9_cls_readout_factorial/seed1
mkdir -p "$logs"

{
    python -u -m scripts.emotic.d9_cls_readout_factorial_eval val "${flags[@]}" &&
    python -u -m scripts.emotic.d9_cls_readout_factorial_eval test "${flags[@]}"
} 2>&1 | tee -a "$logs/$phase.log"
