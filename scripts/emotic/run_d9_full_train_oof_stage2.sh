#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode="${1:?usage: $0 smoke|formal}"
case "$mode" in smoke|formal) ;; *) exit 2 ;; esac

export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
name=d9_full_train_oof_cls
out="output/$name/seed1/$mode"
logs="logs/$name/seed1"
anchor="../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/$mode"
baseline="../multi-lane-main-d9-full-train-loss-eight/output/d9_full_train_loss_eight/seed1/$mode"
common=(--mode "$mode" --anchored "$anchor" --out "$out")
read -r -a gpus <<< "${D9_OOF_GPUS:-0 1 2 3 4}"
if [[ ${#gpus[@]} -ne 5 ]] || [[ $(printf '%s\n' "${gpus[@]}" | sort -u | wc -l) -ne 5 ]]; then
    echo 'Set D9_OOF_GPUS to 5 distinct space-separated GPU IDs.' >&2
    exit 2
fi
mkdir -p "$logs"

capture_split() {
    local split="$1" fold failed=0
    local -a children=() flags=()
    if [[ "$split" == test ]]; then flags+=(--validation-seal "$out/validation_seal.json"); fi
    for fold in 0 1 2 3 4; do
        CUDA_VISIBLE_DEVICES="${gpus[$fold]}" "$python" -u -m scripts.emotic.d9_full_train_oof_capture \
            "${common[@]}" --fold "$fold" --split "$split" --branches "$out/branches/fold$fold" \
            "${flags[@]}" >> "$logs/stage2_${mode}_${split}_fold${fold}.log" 2>&1 &
        children+=("$!")
    done
    for fold in 0 1 2 3 4; do
        if ! wait "${children[$fold]}"; then
            tail -25 "$logs/stage2_${mode}_${split}_fold${fold}.log" >&2
            failed=1
        fi
    done
    return "$failed"
}

capture_split train
"$python" -u -m scripts.emotic.d9_full_train_oof_fit "${common[@]}" --baseline "$baseline" \
    2>&1 | tee "$logs/stage2_${mode}_fit.log"
for split in val test; do
    capture_split "$split"
    "$python" -u -m scripts.emotic.d9_full_train_oof_eval "$split" "${common[@]}" --baseline "$baseline" \
        2>&1 | tee "$logs/stage2_${mode}_${split}.log"
done
