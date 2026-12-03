#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "${1:-}" in
    smoke) flags=(--smoke) ;;
    formal) flags=() ;;
    *) echo "Usage: $0 smoke|formal" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
logs=logs/d9_clip_face_signal/seed1
mkdir -p "$logs"
exec > >(tee -a "$logs/$1.log") 2>&1
for split in train val; do
    python -u -m scripts.emotic.d9_clip_face_teacher "$split" "${flags[@]}"
done
python -u -m scripts.emotic.d9_clip_face_signal_eval val "${flags[@]}"
python -u -m scripts.emotic.d9_clip_face_teacher test "${flags[@]}"
python -u -m scripts.emotic.d9_clip_face_signal_eval test "${flags[@]}"
