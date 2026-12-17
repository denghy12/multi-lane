#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_oof/seed1
out=output/pcps_oof/seed1
mkdir -p "$log" "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1
py=/opt/conda/envs/ddp/bin/python
phase=${1:-joint}
exec 9>"$log/$phase.lock"
flock -n 9
trap 'echo "$?" > "$log/$phase.status"' EXIT
echo running > "$log/$phase.status"
git rev-parse HEAD |tee "$log/$phase.commit"
date
run8(){
    local cmd=$1 action=$2 offset=$3 rc=0
    local pids=()
    for gpu in {0..7};do
        CUDA_VISIBLE_DEVICES=$gpu "$py" -u -m scripts.emotic."$cmd" "$action" "$((gpu+offset))" >>"$log/${phase}_$gpu.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}";do wait "$pid" || rc=1;done
    return "$rc"
}
case "$phase" in
    joint)
        CUDA_VISIBLE_DEVICES="" "$py" -m unittest discover -s tests -p 'test_pcps*.py' -v
        CUDA_VISIBLE_DEVICES="" "$py" -m unittest discover -s tests -p 'test_guard.py' -v
        CUDA_VISIBLE_DEVICES=0 "$py" -u -m scripts.emotic.pcps_oof_joint smoke 0
        run8 pcps_oof_joint train -1
        ;;
    shared)
        run8 pcps_oof_shared fit 0
        ;;
    gates)
        run8 pcps_oof_eval fit 0
        ;;
    score)
        if [ ! -s "$out/validation_seal.json" ];then
            run8 pcps_oof_eval val 0
            CUDA_VISIBLE_DEVICES=0 "$py" -u -m scripts.emotic.pcps_oof_eval seal
        fi
        run8 pcps_oof_eval test 0
        CUDA_VISIBLE_DEVICES=0 "$py" -u -m scripts.emotic.pcps_oof_eval report
        ;;
    *) exit 2 ;;
esac
date
