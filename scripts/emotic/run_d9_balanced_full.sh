#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/../.."
phase=${1:?usage: smoke or formal}
case "$phase" in
    smoke) seeds=(1); end_task=0; flags=(--smoke) ;;
    formal) seeds=(1 0 2); end_task=7; flags=() ;;
    *) exit 2 ;;
esac
IFS=, read -ra gpus <<< "${D9_GPUS:-0,1,2,3,4,5}"
if (( ${#gpus[@]} < 2 * ${#seeds[@]} )); then exit 2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
out=output/d9_full_balanced_batches/$phase
logs=logs/d9_full_balanced_batches/$phase
mkdir -p "$logs"
run_phase() {
    local what=$1 slot=0 pid failures=0 seed mode directory log
    local -a pids=() args=()
    for seed in "${seeds[@]}"; do
        for mode in random balanced; do
            directory="$out/seed$seed/$mode"
            log="$logs/seed${seed}_${mode}_${what}.log"
            args=(--root "$directory" --last-task "$end_task" --workers "${D9_WORKERS:-3}" "${flags[@]}")
            if [[ "$what" == train ]]; then
                CUDA_VISIBLE_DEVICES="${gpus[$slot]}" python -u -m scripts.emotic.d9_balanced_full_train "${args[@]}" --seed "$seed" --mode "$mode" > "$log" 2>&1 &
            else
                CUDA_VISIBLE_DEVICES="${gpus[$slot]}" python -u -m scripts.emotic.d9_balanced_full_eval "${args[@]}" --split "$what" > "$log" 2>&1 &
            fi
            pids+=("$!")
            slot=$((slot + 1))
        done
    done
    for pid in "${pids[@]}"; do wait "$pid" || failures=1; done
    if (( failures )); then tail -n 6 "$logs/"*"_$what.log"; return 1; fi
}
run_phase train
run_phase val
run_phase test
