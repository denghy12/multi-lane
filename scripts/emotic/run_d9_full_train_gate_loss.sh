#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

mode="${1:?usage: $0 smoke|formal}"
case "$mode" in smoke|formal) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
python="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
out="output/d9_full_train_gate_loss/seed1/$mode"
logs="logs/d9_full_train_gate_loss/seed1"
source_dir="../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/$mode"
task0_dir="../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/$mode"
common=(--mode "$mode" --source "$source_dir" --out "$out")
methods=(bce asl2 asl4 balanced_bce guard01 guard03)
mkdir -p "$logs" "$out"

children=()
for method in "${methods[@]}"; do
    "$python" -u -m scripts.emotic.d9_full_train_gate_loss_fit "${common[@]}" \
        --method "$method" --task0-source "$task0_dir" > "$logs/${mode}_fit_${method}.log" 2>&1 &
    children+=("$!")
done
status=0
for child in "${children[@]}"; do
    wait "$child" || status=1
done
if ((status)); then
    for method in "${methods[@]}"; do tail -12 "$logs/${mode}_fit_${method}.log"; done
    exit 1
fi

for split in val test; do
    "$python" -u -m scripts.emotic.d9_full_train_gate_loss_eval "$split" "${common[@]}" \
        2>&1 | tee "$logs/${mode}_${split}.log"
done
"$python" -u -m scripts.emotic.d9_full_train_gate_loss_audit "${common[@]}" \
    2>&1 | tee "$logs/${mode}_audit.log"
