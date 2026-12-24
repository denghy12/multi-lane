#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
d=logs/bold_tune/seed1
q=output/bold_tune/seed1
mkdir -p "$d" "$q"
exec 9>"$d/run.lock"
flock -n 9
phase=${1:-all}
echo running > "$d/$phase.status"
trap 'echo "$?" > "$d/$phase.status"' EXIT
date
git rev-parse HEAD
if [[ $phase == capture || $phase == all ]]; then
    "$py" -m unittest discover -s tests -p test_bold_tune.py -v 2>&1 | tee "$d/unit_capture.log"
    CUDA_VISIBLE_DEVICES=0 "$py" -u -m scripts.bold.tune_capture 0 --smoke
    pids=()
    for gpu in {0..6}; do
        CUDA_VISIBLE_DEVICES=$gpu "$py" -u -m scripts.bold.tune_capture "$gpu" >> "$d/fold$gpu.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if ((status)); then exit 1; fi
fi
if [[ $phase == screen || $phase == tune || $phase == all ]]; then
    export CUDA_VISIBLE_DEVICES=""
    "$py" -m unittest discover -s tests -p test_bold_tune.py -v 2>&1 | tee "$d/unit_tune.log"
    "$py" -u -m scripts.bold.tune smoke
    "$py" -u -m scripts.bold.tune search
fi
if [[ $phase == confirm || $phase == tune || $phase == all ]]; then
    CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.bold.tune confirm
fi
date
