#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/opt/conda/envs/ddp/bin/python}
IFS=, read -ra gpus <<< "${D9_GPUS:-0,1}"
[[ ${#gpus[@]} -eq 2 && "${gpus[0]}" != "${gpus[1]}" ]]
out=output/d9_shift_rank/seed1
logs=logs/d9_shift_rank/seed1
mkdir -p "$out" "$logs"
exec 9>"$out/.experiment.lock"
flock -n 9 || exit 2
exec > >(tee -a "$logs/run.log") 2>&1
trap 'code=$?; echo "$code" > "$out/exit.status"' EXIT
date -Is
git rev-parse HEAD
"$py" -m unittest discover -s tests -p 'test_d9_shift_rank*.py'
for phase in smoke formal; do
    flags=()
    if [[ "$phase" == smoke ]]; then flags+=(--smoke); fi
    root="$out/$phase"
    mkdir -p "$root" "$logs/$phase"
    arms=(baseline rank)
    pids=()
    for i in 0 1; do
        arm=${arms[$i]}
        CUDA_VISIBLE_DEVICES=${gpus[$i]} "$py" -u -m scripts.emotic.d9_shift_rank_train \
            --arm "$arm" --root "$root/$arm" --workers 2 "${flags[@]}" > "$logs/$phase/$arm.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then tail -35 "$logs/$phase/baseline.log" "$logs/$phase/rank.log"; exit 1; fi
    "$py" -m scripts.emotic.d9_shift_rank_budget --root "$root" "${flags[@]}"
    for split in val test; do
        if ! CUDA_VISIBLE_DEVICES=${gpus[0]} "$py" -u -m scripts.emotic.d9_shift_rank_eval \
                --root "$root" --split "$split" --workers 2 "${flags[@]}" > "$logs/$phase/$split.log" 2>&1; then
            tail -40 "$logs/$phase/$split.log"; exit 1
        fi
        tail -5 "$logs/$phase/$split.log"
    done
    date -Is
done
