#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

mode="${1:?usage: $0 smoke|formal}"
case "$mode" in
    smoke) tasks=(0) ;;
    formal) tasks=(3 0 1 4 5 7 2 6) ;;
    *) exit 2 ;;
esac

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
python="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
name=d9_full_train_loss_eight
out="output/$name/seed1/$mode"
logs="logs/$name/seed1"
source_dir="../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/$mode"
task0_dir="../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/$mode"
historical="../multi-lane-main-d9-full-train-gate-loss/output/d9_full_train_gate_loss/seed1/$mode"
common=(--mode "$mode" --source "$source_dir" --out "$out")
methods=(bce asl4 balanced_bce guard01 db hill)
mkdir -p "$logs" "$out"

# Each task/loss fit writes its own artifacts and holds no GPU resources.
for ((first=0; first<${#tasks[@]}; first+=2)); do
    children=()
    for task in "${tasks[@]:first:2}"; do
        for method in "${methods[@]}"; do
            "$python" -u -m scripts.emotic.d9_full_train_loss_eight_fit "${common[@]}" \
                --task "$task" --method "$method" --task0-source "$task0_dir" --previous-task0 "$historical" \
                >"$logs/${mode}_fit_task${task}_${method}.log" 2>&1 &
            children+=("$!")
        done
    done
    failed=0
    for pid in "${children[@]}"; do wait "$pid" || failed=1; done
    if ((failed)); then
        for task in "${tasks[@]:first:2}"; do
            for method in "${methods[@]}"; do tail -12 "$logs/${mode}_fit_task${task}_${method}.log"; done
        done
        exit 1
    fi
done
for split in val test; do
    "$python" -u -m scripts.emotic.d9_full_train_loss_eight_eval "$split" "${common[@]}" \
        2>&1 | tee "$logs/${mode}_${split}.log"
done
"$python" -u -m scripts.emotic.d9_full_train_loss_eight_audit "${common[@]}" --task0-result "$historical" \
    2>&1 | tee "$logs/${mode}_audit.log"
