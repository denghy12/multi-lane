#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
log=logs/d9_vi_strict/seed1
mkdir -p "$log"
exec 9>"$log/pipeline.lock"
flock -n 9
trap 'echo "$?" > "$log/exit.status"' EXIT
echo running > "$log/exit.status"
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
run_phase() {
    local name=$1
    shift
    echo "$(date -Is) $name"
    "$py" -u "$@" >> "$log/$name.log" 2>&1
}
git rev-parse HEAD
for test in vi_strict vi_repair b_refine_gradient; do
    run_phase "test_$test" -m unittest discover -s tests -p "test_d9_$test.py" -v
done
run_phase smoke_train -m scripts.emotic.d9_vi_strict --workers 8 --smoke
run_phase train -m scripts.emotic.d9_vi_strict --workers "${WORKERS:-18}"
run_phase smoke_val -m scripts.emotic.d9_vi_strict_eval val --smoke
run_phase val -m scripts.emotic.d9_vi_strict_eval val
run_phase test -m scripts.emotic.d9_vi_strict_eval test
echo "$(date -Is) complete"
