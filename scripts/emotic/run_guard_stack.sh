#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_guard/seed1
out=output/pcps_guard/seed1/formal
exec 7>"$log/stack.lock"
flock -n 7
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1
py=/opt/conda/envs/ddp/bin/python
trap 'echo "$?" > "$log/stack.status"' EXIT
echo running > "$log/stack.status"
git rev-parse HEAD |tee "$log/stack.commit"
function wait_feature(){
    local tag=$1 index=$2 ticket=train
    if [[ "$tag" != full && -s "$log/folds.status" ]];then ticket=folds;fi
    until [[ -s "$out/features/$tag/train/task$index.json" ]];do
        [[ $(cat "$log/$ticket.status") == running ]] || return 1
        sleep 3
    done
}
function stack_task(){
    local t=$1 tag free
    export CUDA_VISIBLE_DEVICES="$t"
    wait_feature full "$t"
    if [[ ! -f "$out/features/full/val/task$t.json" ]];then
        until (( $(nvidia-smi -i "$t" --query-gpu=memory.free --format=csv,noheader,nounits) > 6100 ));do sleep 4;done
        "$py" -u -m scripts.emotic.guard_train val "$t"
    fi
    for tag in fold{0..6};do wait_feature "$tag" "$t";done
    "$py" -u -m scripts.emotic.guard_fit "$t"
    echo "Fit complete $t"
}
pids=()
for t in {0..7};do
    stack_task "$t" >>"$log/fit$t.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
date
exit "$rc"
