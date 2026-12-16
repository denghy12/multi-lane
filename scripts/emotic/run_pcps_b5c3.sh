#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_b5c3/seed1
out=output/pcps_b5c3/seed1
mkdir -p "$log" "$out"
exec 9>"$log/train.lock"
flock -n 9
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1
py=/opt/conda/envs/ddp/bin/python
trap 'echo "$?" > "$log/train.status"' EXIT
echo running > "$log/train.status"
date
git rev-parse HEAD |tee "$log/train.commit"
"$py" -m unittest discover -s tests -p 'test_pcps*.py' -v
"$py" -u -m scripts.emotic.pcps_train prepare
CUDA_VISIBLE_DEVICES=0 "$py" -u -m scripts.emotic.pcps_train smoke
worker(){
    local gpu=$1 name=full depth status
    if ((gpu)); then name=fold$((gpu-1));fi
    for depth in 72 24 4 0; do
        if CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m scripts.emotic.pcps_train "$name" --depth "$depth"; then
            return 0
        else
            status=$?
            if [[ $status != 75 ]];then return "$status";fi
        fi
    done
    return 75
}
pids=()
for gpu in {0..7};do
    worker "$gpu" >>"$log/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
date
exit "$status"
