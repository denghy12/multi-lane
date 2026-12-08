#!/usr/bin/env bash
# Three independent, single-Full runs. The requested scope is Task 0.
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${PYTHON:-/opt/conda/envs/ddp/bin/python}
export PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=output/d9_full_crop_retry/task0_seed1
logs=logs/d9_full_crop_retry/task0_seed1
mkdir -p "$out" "$logs"
exec 9>"$out/.pipeline.lock"
flock -n 9 || exit 1
exec > >(tee -a "$logs/pipeline.log") 2>&1
trap 'status=$?; echo "$status" > "$out/exit.status"' EXIT
IFS=, read -ra gpus <<< "${D9_GPUS:-0,1,2}"
[[ ${#gpus[@]} -eq 3 ]]
modes=(historical random_retry miss_retry)
echo "Started $(date -Is) $(git rev-parse HEAD), devices ${gpus[*]}"
"$py" -m unittest discover -s tests -p 'test_d9_full_crop*.py'
for phase in smoke formal; do
    flags=()
    if [[ $phase == smoke ]]; then flags+=(--smoke); fi
    for step in train val test; do
        pids=()
        for i in "${!modes[@]}"; do
            arm=${modes[i]}
            root="$out/$phase/$arm"
            file="$logs/${phase}_${arm}_${step}.log"
            args=(--root "$root" --last-task 0 --workers 2 "${flags[@]}")
            if [[ $step == train ]]; then
                cmd=(scripts.emotic.d9_balanced_full_train --mode "$arm" --seed 1)
            else
                cmd=(scripts.emotic.d9_balanced_full_eval --split "$step" --batch-size 64 --full-only)
            fi
            CUDA_VISIBLE_DEVICES="${gpus[i]}" "$py" -u -m "${cmd[@]}" "${args[@]}" >"$file" 2>&1 &
            pids+=("$!")
        done
        failed=0
        for i in "${!pids[@]}"; do
            if ! wait "${pids[i]}"; then tail -18 "$logs/${phase}_${modes[i]}_${step}.log"; failed=1; fi
        done
        if (( failed != 0 )); then exit 1; fi
        echo "Finished $phase $step $(date -Is)"
    done
done
echo "Completed $(date -Is)"
