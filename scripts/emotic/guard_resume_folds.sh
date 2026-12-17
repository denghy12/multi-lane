#!/usr/bin/env bash
# Resume interrupted holdout captures without touching a running deployment model.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_guard/seed1
exec 8>"$log/folds.lock"
flock -n 8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1
py=/opt/conda/envs/ddp/bin/python
trap 'echo "$?" > "$log/folds.status"' EXIT
echo running > "$log/folds.status"
git rev-parse HEAD |tee "$log/folds.commit"
pids=()
for gpu in {1..7};do
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m scripts.emotic.guard_train train "$((gpu-1))" >>"$log/resume$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
exit "$rc"
