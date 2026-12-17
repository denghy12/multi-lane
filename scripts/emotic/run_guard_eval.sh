#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_guard/seed1
out=output/pcps_guard/seed1/formal
exec 6>"$log/evaluation.lock"
flock -n 6
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1
py=/opt/conda/envs/ddp/bin/python
trap 'echo "$?" > "$log/evaluation.status"' EXIT
echo running > "$log/evaluation.status"
git rev-parse HEAD |tee "$log/evaluation.commit"
function val(){
    local t=$1
    until [[ -s "$out/fit/task$t.json" ]];do
        [[ $(cat "$log/stack.status") == running ]] || return 1
        sleep 3
    done
    CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.guard_eval val "$t"
}
function assess(){
    local t=$1
    CUDA_VISIBLE_DEVICES="$t" "$py" -u -m scripts.emotic.guard_train test "$t"
    CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.guard_eval test "$t"
}
function wait_all(){
    local rc=0 pid
    for pid in "$@";do wait "$pid" || rc=1;done
    return "$rc"
}
pids=()
for t in {0..7};do
    val "$t" >>"$log/val$t.log" 2>&1 &
    pids+=("$!")
done
wait_all "${pids[@]}"
CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.guard_eval seal
echo "$(date) Validation sealed. Starting Test."
CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.guard_data test
pids=()
for t in {0..7};do
    assess "$t" >>"$log/test$t.log" 2>&1 &
    pids+=("$!")
done
wait_all "${pids[@]}"
CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.guard_eval report
date
