#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_guard/seed1
out=output/pcps_guard/seed1
mkdir -p "$log" "$out"
exec 9>"$log/train.lock"
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1
py=/opt/conda/envs/ddp/bin/python
trap 'echo "$?" > "$log/train.status"' EXIT
echo running > "$log/train.status"
date
git rev-parse HEAD |tee "$log/train.commit"
CUDA_VISIBLE_DEVICES="" "$py" -m unittest discover -s tests -p 'test_guard.py' -v
for split in train val;do
    CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.guard_data "$split"
done
CUDA_VISIBLE_DEVICES=0 "$py" -u -m scripts.emotic.guard_train smoke
date
pids=()
for gpu in {0..7};do
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m scripts.emotic.guard_train train "$((gpu-1))" >>"$log/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
date
exit "$status"
