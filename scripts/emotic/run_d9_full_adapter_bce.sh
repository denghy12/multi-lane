#!/usr/bin/env bash
# Run from the repository root on the training server.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${1:-0}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/opt/conda/envs/ddp/bin/python}
out=output/d9_full_adapter_bce/seed1
logs=logs/d9_full_adapter_bce/seed1
ref=../multi-lane-main-d9-protected-fixed-20261117/output/d9_protected_fixed/seed1_20261117/fixed
mkdir -p "$out" "$logs"
# The main pipeline remains the single evaluator for both arms. An early
# training process writes the same checkpoints the normal resume path reads.
if [[ ${2:-} == train-no-adapter ]]; then
    exec "$py" -u -m scripts.emotic.run_d9_relation_training --mode fixed --protect-branches \
        --disable-full-adapter --output "$out/no_adapter/formal" --precision bf16 --workers 2 --micro-batch-size 64
fi
exec 9>"$out/.pipeline.lock"
flock -n 9 || { echo "This experiment is already running" >&2; exit 1; }
exec > >(tee -a "$logs/pipeline.log") 2>&1
trap 'code=$?; echo "$code" > "$out/exit.status"' EXIT
echo "Started $(date -Is) on GPU $CUDA_VISIBLE_DEVICES; commit $(git rev-parse HEAD)"
"$py" -m unittest discover -s tests -p 'test_d9_relation*.py'
"$py" -u -m scripts.emotic.verify_d9_full_adapter_first_batch --reference-root "$ref" --output "$out/first_batch.json"
for phase in smoke formal; do
    for arm in adapter_bce no_adapter; do
        arm_out="$out"
        route=(--full-adapter-loss bce)
        if [[ $arm == no_adapter ]]; then
            arm_out="$out/no_adapter"
            route=(--disable-full-adapter)
        fi
        root="$arm_out/$phase"
        batch=64
        args=()
        if [[ $phase == smoke ]]; then
            batch=4
            args+=(--smoke)
        fi
        echo "Starting $phase $arm training $(date -Is)"
        "$py" -u -m scripts.emotic.run_d9_relation_training --mode fixed --protect-branches "${route[@]}" \
            --output "$root" --precision bf16 --workers 2 --micro-batch-size "$batch" "${args[@]}"
        for split in val test; do
            "$py" -u -m scripts.emotic.evaluate_d9_relation --root "$root" --split "$split" \
                --batch-size "$batch" --workers 2 "${args[@]}"
        done
        if [[ $phase == formal ]]; then
            "$py" -m scripts.emotic.summarize_d9_full_adapter_bce --root "$root" --reference "$ref" | tee "$arm_out/full_map.md"
        fi
    done
done
echo "Completed $(date -Is)"
