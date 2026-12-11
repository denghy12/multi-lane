#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_discrete_direct/seed1
mkdir -p "$log"
exec 9>"$log/.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
run() { "$py" -u -m scripts.emotic.d9_k7_consistent --family direct_hard "$@"; }
trap 'echo "$?" > "$log/exit.status"' EXIT
"$py" -m unittest discover -s tests -p test_d9_b_refine_gradient.py -v >"$log/gradient.log" 2>&1
run fit --task 1 --smoke >"$log/fit_smoke.log" 2>&1
jobs=()
for task in {0..7}; do
    run fit --task "$task" >"$log/fit$task.log" 2>&1 &
    jobs+=("$!")
done
failed=0
for pid in "${jobs[@]}"; do wait "$pid" || failed=1; done
((failed == 0))
run val --smoke >"$log/val_smoke.log" 2>&1
run val >"$log/val.log" 2>&1
run test >"$log/test.log" 2>&1
echo 'Completed 8-task DiscreteLoss direct correction comparison'
