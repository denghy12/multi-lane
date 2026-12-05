#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode="${1:?usage: $0 smoke|formal}"
case "$mode" in smoke|formal) ;; *) exit 2 ;; esac

export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
name=d9_full_train_oof_eight
out="output/$name/seed1/$mode"
logs="logs/$name/seed1"
source="../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/$mode"
anchor="../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/$mode"
prior="../multi-lane-main-d9-full-train-oof-cls/output/d9_full_train_oof_cls/seed1/$mode"
baseline="../multi-lane-main-d9-full-train-loss-eight/output/d9_full_train_loss_eight/seed1/$mode"
common=(--mode "$mode" --source "$source" --out "$out")
fit_common=("${common[@]}" --anchored "$anchor" --previous-task0 "$prior" --baseline "$baseline")
read -r -a gpus <<< "${D9_OOF_GPUS:-0 1 2 3 4}"
if [[ ${#gpus[@]} -ne 5 ]] || [[ $(printf '%s\n' "${gpus[@]}" | sort -u | wc -l) -ne 5 ]]; then
    echo 'Set D9_OOF_GPUS to 5 distinct space-separated GPU IDs.' >&2
    exit 2
fi
mkdir -p "$logs"

"$python" -u -m scripts.emotic.d9_full_train_oof_eight_partition "${common[@]}" \
    --task0-source "$anchor" --previous-task0 "$prior" | tee "$logs/${mode}_partition.log"
bash scripts/emotic/run_d9_full_train_oof_eight_stage1.sh "$mode"

capture_split() {
    local split="$1" fold failed=0
    local -a children=() flags=()
    if [[ "$split" == test ]]; then flags+=(--validation-seal "$out/validation_seal.json"); fi
    for fold in 0 1 2 3 4; do
        CUDA_VISIBLE_DEVICES="${gpus[$fold]}" "$python" -u -m scripts.emotic.d9_full_train_oof_eight_capture \
            "${common[@]}" --fold "$fold" --split "$split" --branches "$out/branches/fold$fold" \
            "${flags[@]}" >> "$logs/${mode}_capture_${split}_fold${fold}.log" 2>&1 &
        children+=("$!")
    done
    for fold in 0 1 2 3 4; do
        if ! wait "${children[$fold]}"; then
            tail -25 "$logs/${mode}_capture_${split}_fold${fold}.log" >&2
            failed=1
        fi
    done
    return "$failed"
}

fit_tasks() {
    local task slot failed=0
    local -a children=() tasks=("$@")
    for task in "${tasks[@]}"; do
        "$python" -u -m scripts.emotic.d9_full_train_oof_eight_fit "${fit_common[@]}" --task "$task" \
            > "$logs/${mode}_fit_task${task}.log" 2>&1 &
        children+=("$!")
    done
    for slot in "${!children[@]}"; do
        if ! wait "${children[$slot]}"; then
            tail -25 "$logs/${mode}_fit_task${tasks[$slot]}.log" >&2
            failed=1
        fi
    done
    return "$failed"
}

if [[ ! -e "$out/validation_seal.json" ]]; then
    capture_split train
    fit_tasks 3 0 1 4
    fit_tasks 2 5 6 7
    capture_split val
fi
"$python" -u -m scripts.emotic.d9_full_train_oof_eight_eval val "${fit_common[@]}" \
    2>&1 | tee "$logs/${mode}_val.log"
capture_split test
"$python" -u -m scripts.emotic.d9_full_train_oof_eight_eval test "${fit_common[@]}" \
    2>&1 | tee "$logs/${mode}_test.log"
