#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_taskcls_text/seed1
mkdir -p "$log"
exec 9>"$log/.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
run() { "$py" -u -m scripts.emotic.d9_taskcls_text "$@"; }
run text
run fit --task 1 --smoke > "$log/smoke_fit.log" 2>&1
jobs=()
for t in {0..7}; do
    run fit --task "$t" >"$log/fit$t.log" 2>&1 &
    jobs+=("$!")
done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
((rc == 0))
run val --smoke
run val
run test
