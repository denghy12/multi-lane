#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
log=logs/bold_b5c3/seed1
base=output/bold_b5c3/seed1
mkdir -p "$log" "$base"
exec 9>"$log/visual.lock"
flock -n 9
echo running > "$log/visual.status"
trap 'echo "$?" > "$log/visual.status"; if [[ -n "${watcher:-}" ]]; then kill "$watcher" || true; fi' EXIT
git rev-parse HEAD
date
"$py" -m unittest discover -s tests -p test_bold_b5c3.py -v 2>&1 | tee "$log/unit.log"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 15 >> "$log/gpu.csv" &
watcher=$!
for mode in smoke formal; do
    mkdir -p "$log/$mode"
    pids=()
    echo "$(date) $mode"
    for gpu in {0..7}; do
        name=full
        if (( gpu )); then name=fold$((gpu-1)); fi
        CUDA_VISIBLE_DEVICES=$gpu "$py" -u -m scripts.bold.train "$mode" "$name" >>"$log/$mode/$name.log" 2>&1 &
        pids+=("$!")
    done
    CUDA_VISIBLE_DEVICES=0 "$py" -u -m scripts.bold.train "$mode" multilane >>"$log/$mode/multilane.log" 2>&1 &
    pids+=("$!")
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status )); then echo "Visual jobs failed in $mode"; exit 1; fi
    echo "$(date) $mode visual training complete"
done
