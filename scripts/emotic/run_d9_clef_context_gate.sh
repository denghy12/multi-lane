#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode="${1:?usage: $0 smoke|formal}"
case "$mode" in smoke|formal) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
out="output/d9_clef_context_gate/seed1/$mode"
logs="logs/d9_clef_context_gate/seed1"
source_dir="../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/$mode"
task0_dir="../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/$mode"
common=(--mode "$mode" --source "$source_dir" --task0-source "$task0_dir" --out "$out")
mkdir -p "$logs" "$out"
capture() {
    "$python" -u -m scripts.emotic.d9_clef_context_capture "$1" "${common[@]}" --batch-size 32 --workers 2 \
        > "$logs/${mode}_capture_$1.log" 2>&1
}
diagnose() {
    "$python" -u -m scripts.emotic.d9_clef_context_diagnose "$1" "${common[@]}" \
        | tee "$logs/${mode}_diagnose_$1.log"
}

capture train
"$python" -u -m scripts.emotic.d9_clef_context_fit "${common[@]}" | tee "$logs/${mode}_fit.log"
capture val
diagnose val
"$python" -u -m scripts.emotic.d9_clef_context_eval val "${common[@]}" | tee "$logs/${mode}_val.log"
"$python" -u -m scripts.emotic.d9_clef_context_eval verify-val "${common[@]}"
capture test
diagnose test
"$python" -u -m scripts.emotic.d9_clef_context_eval test "${common[@]}" | tee "$logs/${mode}_test.log"
