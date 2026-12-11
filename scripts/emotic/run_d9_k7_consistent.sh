#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_k7_consistent/seed1
mkdir -p "$log"
exec 9>"$log/.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
run() { "$py" -u -m scripts.emotic.d9_k7_consistent "$@"; }
"$py" -m unittest discover -s tests -p test_d9_b_refine_gradient.py -v >"$log/gradient.log" 2>&1
run fit --task 1 --smoke >"$log/train_smoke.log" 2>&1
for start in 0 4; do
    pids=()
    for ((task=start; task<start+4; ++task)); do
        run fit --task "$task" >"$log/fit$task.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0)) || exit 1
done
run val --smoke >"$log/val_smoke.log" 2>&1
run val >"$log/val.log" 2>&1
run test >"$log/test.log" 2>&1
echo 'Completed 8-task evaluation'
