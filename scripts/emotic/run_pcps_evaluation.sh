#!/usr/bin/env bash
# Re-entrant queue. Schedule independent CPU fits while the next stage trains.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_b5c3/seed1
out=output/pcps_b5c3/seed1/formal
mkdir -p "$log"
exec 8>"$log/eval.lock"
flock -n 8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
trap 'echo "$?" > "$log/eval.status"' EXIT
echo running > "$log/eval.status"
git rev-parse HEAD |tee "$log/eval.commit"
cpu() { local module=$1; shift; CUDA_VISIBLE_DEVICES="" "$py" -u -m "scripts.emotic.pcps_$module" "$@"; }
wait_checkpoint(){
    local file=$1
    until [[ -s "$file" ]];do
        if [[ $(cat "$log/train.status") != running && ! -s "$file" ]];then
            echo "Missing $file after training stopped" >&2
            return 1
        fi
        sleep 12
    done
}
capture(){
    local gpu=$1 t=$2 f=$3 split=$4 available
    # Allow the current visual model to drain its queue before a second
    # process opens the device. Caching is bounded to real upcoming inputs.
    for attempt in 1 2 3; do
        while true;do
            available=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            if ((available>=6000));then break;fi
            sleep 5
        done
        if CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m scripts.emotic.pcps_capture "$split" "$t" "$f";then
            return 0
        fi
        sleep 15
    done
    return 1
}
collect(){
    local gpu=$1 name=full t=$2
    if ((gpu)); then name=fold$((gpu-1));fi
    wait_checkpoint "$out/branches/$name/compact_checkpoints/task$t.pth"
    capture "$gpu" "$t" "$((gpu-1))" train
}
wait_jobs(){
    local rc=0 pid
    for pid in "$@"; do wait "$pid" || rc=1;done
    return "$rc"
}
for t in {0..7}; do
    if [[ ! -s "$out/audit/task$t.json" ]];then
        cpu fit audit "$t" >"$log/audit$t.log" 2>&1
    fi
done
if [[ ! -s "$out/diagnostic/val/prefix8.json" ]]; then
    cpu eval check >"$log/replay_check.log" 2>&1
fi
echo "$(date) baseline checks passed"
for t in {0..7};do
    if [[ -s "$out/predictions/val/prefix$((t+1)).json" ]];then continue;fi
    echo "$(date) Waiting for task $t checkpoints"
    pids=()
    for gpu in {0..7};do
        collect "$gpu" "$t" >>"$log/capture$gpu.log" 2>&1 &
        pids+=("$!")
    done
    wait_jobs "${pids[@]}"
    echo "$(date) Fitting task $t"
    cpu fit fit "$t" >>"$log/fit$t.log" 2>&1 &
    fitpid=$!
    capture "$((t%8))" "$t" -1 val >>"$log/val_capture.log" 2>&1
    wait "$fitpid"
    cpu eval val "$t" >>"$log/val.log" 2>&1
    echo "$(date) Validated task $t"
done
until [[ $(cat "$log/train.status") != running ]];do sleep 5;done
[[ $(cat "$log/train.status") == 0 ]]
cpu report seal
echo "$(date) Sealed Validation, starting Test"
cpu report ci_val >"$log/ci_val.log" 2>&1 &
valpid=$!
cpu report plot >"$log/plot.log" 2>&1 &
plotpid=$!
pids=()
for t in {0..7};do
    (capture "$t" "$t" -1 test && cpu eval test "$t") >>"$log/test$t.log" 2>&1 &
    pids+=("$!")
done
wait_jobs "${pids[@]}"
cpu report test >"$log/test.log" 2>&1
cpu report ci_test >"$log/ci_test.log" 2>&1
wait_jobs "$valpid" "$plotpid"
date
echo 'Completed seed 1 B5-C3'
