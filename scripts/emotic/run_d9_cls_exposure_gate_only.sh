#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "${1:-}" in
    smoke) flags=(--smoke) ;;
    formal) flags=() ;;
    *) echo "Usage: $0 smoke|formal" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/d9_cls_exposure_gate_only/seed1
mkdir -p "$logs"
exec > >(tee -a "$logs/$1.log") 2>&1
for split in val test; do
    python -u -m scripts.emotic.d9_cls_exposure_gate_only_eval "$split" "${flags[@]}"
done
if [[ $1 == formal ]]; then
    python -u -m scripts.emotic.d9_cls_exposure_gate_only_intervals
fi
