#!/usr/bin/env bash
# Independent timing run after all GPU work. CPU inference statistics may overlap.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_b5c3/seed1
out=output/pcps_b5c3/seed1/formal
exec 7>"$log/profile.lock"
flock -n 7
trap 'echo "$?" > "$log/profile.status"' EXIT
echo running >"$log/profile.status"
git rev-parse HEAD |tee "$log/profile.commit"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
until [[ -f "$out/predictions/test/prefix8.json" ]];do
    [[ $(cat "$log/eval.status") == running ]]
    sleep 10
done
for i in {1..12};do
    gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |awk -F, '$1<8 && $2<300{print $1;exit}')
    if [[ -n "$gpu" ]];then
        export CUDA_VISIBLE_DEVICES="$gpu"
        /opt/conda/envs/ddp/bin/python -u -m scripts.emotic.pcps_profile
        exit 0
    fi
    sleep 10
done
echo "No free GPU for an isolated timing measurement" >&2
exit 1
