#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
log=logs/bold_b5c3/seed1
mkdir -p "$log"
exec 9>"$log/teacher.lock"
flock -n 9
echo running > "$log/teacher.status"
trap 'echo "$?" > "$log/teacher.status"' EXIT
date; git rev-parse HEAD
pids=()
for gpu in {0..7}; do
    CUDA_VISIBLE_DEVICES=$gpu "$py" -u -m scripts.bold.teacher --rank "$gpu" >> "$log/encode$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then exit 1; fi
CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.bold.teacher
date
