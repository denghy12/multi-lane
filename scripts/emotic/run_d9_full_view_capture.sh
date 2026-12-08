#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=output/d9_full_view_ranking/seed1
logs=logs/d9_full_view_ranking/seed1
mkdir -p "$out" "$logs"
exec 9>"$out/.capture.lock"
flock -n 9 || exit 2
exec > >(tee -a "$logs/capture.log") 2>&1
trap 's=$?; echo "$s" > "$out/capture_exit.status"' EXIT
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
py=${PYTHON:-/opt/conda/envs/ddp/bin/python}
IFS=, read -ra gpus <<< "${D9_GPUS:-0,1,2,3}"
(( ${#gpus[@]} > 0 ))
date -Is
"$py" -m unittest discover -s tests -p 'test_d9_validation_perturbations.py'
CUDA_VISIBLE_DEVICES=${gpus[0]} "$py" -u -m scripts.emotic.d9_full_view_capture --root "$out/smoke" --task 7 --smoke
tasks=(7 6 5 4 3 2 1)
for ((i=0; i<${#tasks[@]}; i+=${#gpus[@]})); do
    pids=()
    for ((j=0; j<${#gpus[@]} && i+j<${#tasks[@]}; j++)); do
        t=${tasks[i+j]}
        CUDA_VISIBLE_DEVICES=${gpus[j]} "$py" -u -m scripts.emotic.d9_full_view_capture --root "$out" --task "$t" > "$logs/task$t.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for ((j=0; j<${#pids[@]}; j++)); do
        wait "${pids[j]}" || failed=1
        tail -4 "$logs/task${tasks[i+j]}.log"
    done
    (( failed == 0 )) || exit 1
done
date -Is
