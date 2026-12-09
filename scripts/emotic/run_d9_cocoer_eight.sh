#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
log=logs/d9_cocoer_eight/seed1
mkdir -p "$log"
read -ra gpus <<< "${D9_GPUS:-0 1 2 3}"
"$py" -m unittest discover -s tests -p 'test_d9_cocoer*.py' -v > "$log/tests.log" 2>&1
for mode in smoke formal; do
    opts=()
    [[ "$mode" == smoke ]] && opts+=(--smoke)
    for phase in fit val test; do
        pids=()
        failed=0
        for task in {0..7}; do
            gpu="${gpus[task % ${#gpus[@]}]}"
            CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m scripts.emotic.d9_cocoer_eight "$phase"                 --task "$task" "${opts[@]}" > "$log/${mode}_${phase}_${task}.log" 2>&1 &
            pids+=("$!")
            if (( ${#pids[@]} == ${#gpus[@]} || task == 7 )); then
                for job in "${pids[@]}"; do wait "$job" || failed=1; done
                (( failed == 0 )) || { echo "Failed $mode $phase, see $log"; exit 1; }
                pids=()
            fi
        done
        if [[ "$phase" != fit ]]; then
            "$py" -u -m scripts.emotic.d9_cocoer_eight "summary_$phase" "${opts[@]}" > "$log/${mode}_summary_${phase}.log" 2>&1
        fi
        echo "$mode $phase complete"
    done
done
