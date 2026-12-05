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
prior="../multi-lane-main-d9-full-train-oof-cls/output/d9_full_train_oof_cls/seed1/$mode"
read -r -a gpus <<< "${D9_OOF_GPUS:-0 1 2 3 4}"
if [[ ${#gpus[@]} -ne 5 ]] || [[ $(printf '%s\n' "${gpus[@]}" | sort -u | wc -l) -ne 5 ]]; then
    echo 'Set D9_OOF_GPUS to 5 distinct space-separated GPU IDs.' >&2
    exit 2
fi
test -s "$out/folds.json"
mkdir -p "$logs"
children=()
for fold in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES="${gpus[$fold]}" "$python" -u -m scripts.emotic.d9_full_train_oof_eight_stage1 \
        --mode "$mode" --manifest "$out/folds.json" --fold "$fold" --output "$out/branches/fold$fold" \
        --task0-root "$prior" --workers 2 >> "$logs/stage1_${mode}_fold${fold}.log" 2>&1 &
    children+=("$!")
    printf 'Task 1–7 %s fold %d on GPU %s (PID %s)\n' "$mode" "$fold" "${gpus[$fold]}" "${children[$fold]}"
done
failed=0
for fold in 0 1 2 3 4; do
    if ! wait "${children[$fold]}"; then
        tail -20 "$logs/stage1_${mode}_fold${fold}.log" >&2
        failed=1
    fi
    test -s "$out/branches/fold$fold/training_complete.json" || failed=1
done
exit "$failed"
