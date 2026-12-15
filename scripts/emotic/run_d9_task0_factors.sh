#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
log=logs/d9_task0_factors/seed1
out=output/d9_task0_factors/seed1
mkdir -p "$log" "$out"
exec 9>"$out/pipeline.lock"
flock -n 9
trap 'rc=$?; echo "$rc" > "$log/exit.status"' EXIT
arms=(000 100 110 111 001 010 011 101)
run() { "$py" -u -m scripts.emotic.d9_task0_factors "$@"; }
echo "Begin $(date -Is) $(git rev-parse HEAD)"
export CUDA_VISIBLE_DEVICES=0
run smoke stream
for stage in smoke formal; do
    mkdir -p "$log/$stage"
    pids=()
    for gpu in "${!arms[@]}"; do
        arm=${arms[$gpu]}
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if ((free<5000)); then echo "GPU $gpu has only $free MiB free"; exit 1; fi
        CUDA_VISIBLE_DEVICES="$gpu" run "$stage" "$arm" > "$log/$stage/$arm.log" 2>&1 &
        pids+=("$!")
    done
    echo "$stage started $(date -Is) ${pids[*]}"
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    if ((fail)); then echo "Failed $stage"; exit 1; fi
    run "$stage" audit
    echo "$stage passed $(date -Is)"
done
