#!/usr/bin/env bash
# Historical single Full with or without an auxiliary fixed-window ranking loss.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/opt/conda/envs/ddp/bin/python}
export CUDA_VISIBLE_DEVICES=${D9_GPU:-0}
out=output/d9_full_aux_rank/seed1
logs=logs/d9_full_aux_rank/seed1
mkdir -p "$out" "$logs"
exec 9>"$out/.experiment.lock"
flock -n 9 || exit 2
exec > >(tee -a "$logs/run.log") 2>&1
trap 'code=$?; echo "$code" > "$out/exit.status"' EXIT
date -Is
git rev-parse HEAD
"$py" -m unittest discover -s tests -p 'test_d9_full_aux_rank*.py'
"$py" -m unittest discover -s tests -p 'test_d9_shift_rank*.py'
for phase in smoke formal; do
    root="$out/$phase"
    directory="$logs/$phase"
    mkdir -p "$root" "$directory"
    flags=()
    if [[ "$phase" == smoke ]]; then flags+=(--smoke); fi
    pids=()
    for arm in baseline rank; do
        "$py" -u -m scripts.emotic.d9_full_aux_rank_train --root "$root/$arm" --arm "$arm" \
            --workers 2 "${flags[@]}" > "$directory/$arm.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then tail -n 35 "$directory/baseline.log" "$directory/rank.log"; exit 1; fi
    "$py" -m scripts.emotic.d9_shift_rank_budget --root "$root" "${flags[@]}"
    for split in val test; do
        if ! "$py" -u -m scripts.emotic.d9_shift_rank_eval --root "$root" --workers 2 --split "$split" \
                "${flags[@]}" > "$directory/$split.log" 2>&1; then
            tail -n 35 "$directory/$split.log"; exit 1
        fi
        "$py" -u -m scripts.emotic.d9_full_aux_rank_audit --root "$root" --split "$split" "${flags[@]}"
        tail -n 1 "$directory/$split.log"
    done
    date -Is
done
