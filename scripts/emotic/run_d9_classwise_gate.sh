#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

mode="${1:-}"
case "$mode" in
    smoke) tasks=(0) ;;
    formal) tasks=(3 0 1 4 5 7 2 6) ;;
    *) echo "Usage: $0 {smoke|formal}" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
source_dir="../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/$mode"
task0_dir="../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/$mode"
out="output/d9_classwise_gate/seed1/$mode"
logs="logs/d9_classwise_gate/seed1"
mkdir -p "$out" "$logs"
common=(--mode "$mode" --source "$source_dir" --out "$out")

for (( start=0; start<${#tasks[@]}; start+=4 )); do
    children=()
    subset=("${tasks[@]:start:4}")
    for task in "${subset[@]}"; do
        "$py" -u -m scripts.emotic.d9_classwise_gate_fit "${common[@]}" --task "$task" \
            --task0-source "$task0_dir" >"$logs/${mode}_fit_task${task}.log" 2>&1 &
        children+=("$!")
    done
    status=0
    for child in "${children[@]}"; do
        wait "$child" || status=1
    done
    if ((status)); then
        for task in "${subset[@]}"; do tail -12 "$logs/${mode}_fit_task${task}.log"; done
        exit 1
    fi
done

for split in val test; do
    "$py" -u -m scripts.emotic.d9_classwise_gate_eval "$split" "${common[@]}" \
        | tee "$logs/${mode}_${split}.log"
done
