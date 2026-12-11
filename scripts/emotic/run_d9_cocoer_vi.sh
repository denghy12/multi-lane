#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_cocoer_vi/seed1
mkdir -p "$log"
exec 9>"$log/.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
run() { "$py" -u -m scripts.emotic.d9_cocoer_vi_eval "$@"; }
trap 'echo "$?" > "$log/exit.status"' EXIT
CUDA_VISIBLE_DEVICES= "$py" -m unittest discover -s tests -p test_d9_b_refine_gradient.py -v >"$log/gradient.log" 2>&1
CUDA_VISIBLE_DEVICES="${D9_VAL_GPU:-3}" run capture --split val >"$log/capture_val.log" 2>&1 &
val_job=$!
CUDA_VISIBLE_DEVICES="${D9_TRAIN_GPU:-2}" run capture --split train >"$log/capture_train.log" 2>&1
wait "$val_job"
CUDA_VISIBLE_DEVICES= run fit --task 1 --smoke >"$log/fit_smoke.log" 2>&1
jobs=()
for task in {0..7}; do
    CUDA_VISIBLE_DEVICES= run fit --task "$task" >"$log/fit$task.log" 2>&1 &
    jobs+=("$!")
done
failed=0
for pid in "${jobs[@]}"; do wait "$pid" || failed=1; done
((failed == 0))
CUDA_VISIBLE_DEVICES= run eval --split val --smoke >"$log/val_smoke.log" 2>&1
CUDA_VISIBLE_DEVICES= run eval --split val >"$log/val.log" 2>&1
CUDA_VISIBLE_DEVICES="${D9_VAL_GPU:-3}" run capture --split test >"$log/capture_test.log" 2>&1
CUDA_VISIBLE_DEVICES= run eval --split test >"$log/test.log" 2>&1
echo 'Completed CocoER V-I soft-target evaluation'
