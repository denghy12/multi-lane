#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/multilane_mv/seed1
mkdir -p "$log"
exec 9>"$log/run.lock"
flock -n 9
trap 'echo "$?" > "$log/train.status"' EXIT
echo running > "$log/train.status"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${PYTHON:-/opt/conda/envs/ddp/bin/python}
date; git status -sb; git rev-parse HEAD
"$py" -m unittest discover -s tests -p 'test_multilane_mv*.py' -v
for mode in smoke formal; do
    args=()
    if [[ "$mode" == smoke ]]; then args=(--smoke); fi
    pids=()
    for view in person face; do
        gpu=${BODY_GPU:-1}
        if [[ "$view" == face ]]; then gpu=${FACE_GPU:-2}; fi
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if ((free < 10000)); then echo "GPU $gpu busy"; exit 1; fi
        CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m scripts.emotic.multilane_mv "$view" "${args[@]}" >> "$log/${mode}_${view}.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if ((rc)); then exit "$rc"; fi
    date; echo "$mode completed"
done
