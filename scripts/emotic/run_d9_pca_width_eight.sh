#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mode=${1:-}
case "$mode" in
    smoke) draws=12 ;;
    formal) draws=400 ;;
    *) echo "Usage: $0 {smoke|formal}" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
source_dir="../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/$mode"
task0_dir="../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/$mode"
out="output/d9_pca_width_eight/seed1/$mode"
logs="logs/d9_pca_width_eight/seed1"
mkdir -p "$out" "$logs"
common=(--mode "$mode" --source "$source_dir" --out "$out")

# Run larger TRAIN cohorts first. Each task writes its own model and log.
tasks=(3 0 1 4 5 7 2 6)
for start in 0 4; do
    children=()
    for task in "${tasks[@]:start:4}"; do
        python -u -m scripts.emotic.d9_pca_width_fit "${common[@]}" --task "$task" \
            --task0-source "$task0_dir" >"$logs/${mode}_fit_task${task}.log" 2>&1 &
        children+=("$!")
    done
    status=0
    for child in "${children[@]}"; do
        wait "$child" || status=1
    done
    if ((status)); then
        for task in "${tasks[@]:start:4}"; do tail -12 "$logs/${mode}_fit_task${task}.log"; done
        exit 1
    fi
done
for split in val test; do
    python -u -m scripts.emotic.d9_pca_width_eval "$split" "${common[@]}"
done
for split in val test; do
    python -u -m scripts.emotic.d9_pca_width_swap "$split" "${common[@]}"
done
python -u -m scripts.emotic.d9_pca_width_replay --source "$source_dir" --out "$out" --draws "$draws"
