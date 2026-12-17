#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/pcps_h/seed1
out=output/pcps_h/seed1
mkdir -p "$log" "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 PYTHONDONTWRITEBYTECODE=1
py=/opt/conda/envs/ddp/bin/python
phase=${1:-path}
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
    path)
        CUDA_VISIBLE_DEVICES="" "$py" -m unittest discover -s tests -p 'test_pcps*.py' -v
        CUDA_VISIBLE_DEVICES="" "$py" -m unittest discover -s tests -p 'test_guard.py' -v
        CUDA_VISIBLE_DEVICES=6 "$py" -u -m scripts.emotic.pcps_h_path smoke 6
        run8 pcps_h_path fit 0
        ;;
    full)
        test "$(cat "$log/path.status")" = 0
        CUDA_VISIBLE_DEVICES=6 "$py" -u -m scripts.emotic.pcps_h_train smoke 6
        worker(){
            local gpu=$1
            export CUDA_VISIBLE_DEVICES=$gpu
            case "$gpu" in
                2) "$py" -u -m scripts.emotic.pcps_h_train train 2 && "$py" -u -m scripts.emotic.pcps_h_train train 3 H10 ;;
                6) "$py" -u -m scripts.emotic.pcps_h_train train 6 && "$py" -u -m scripts.emotic.pcps_h_train train 3 H0 ;;
                3) "$py" -u -m scripts.emotic.pcps_h_train train 3 H ;;
                *) "$py" -u -m scripts.emotic.pcps_h_train train "$gpu" ;;
            esac
        }
        pids=()
        for gpu in {0..7}; do
            worker "$gpu" >>"$log/full_$gpu.log" 2>&1 &
            pids+=("$!")
        done
        rc=0
        for pid in "${pids[@]}";do wait "$pid" || rc=1;done
        test "$rc" = 0
        ;;
    eval)
        test "$(cat "$log/full.status")" = 0
        if ! [ -s "$out/validation_seal.json" ];then
            run8 pcps_h_eval val 0
            CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.pcps_h_eval seal
        fi
        run8 pcps_h_eval test 0
        CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.pcps_h_eval report
        CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.pcps_h_eval intervals
        ;;
    exposure)
        test -s "$out/validation_seal.json"
        mkdir -p "$out/analysis"
        run8 pcps_h_exposure inspect 0
        ;;
    *) exit 2 ;;
esac
date
