#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_learn_accept/seed1
mkdir -p "$log"
exec 9>"$log/pipeline.lock"
flock -n 9
trap 'echo "$?" > "$log/exit.status"' EXIT
echo running > "$log/exit.status"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
run_phase() {
    local phase="$1"
    shift
    echo "$(date -Is) $phase"
    "$py" -u "$@" >>"$log/$phase.log" 2>&1
}
git rev-parse HEAD
run_phase unit -m unittest discover -s tests -p test_d9_learn_accept.py -v
run_phase train_smoke -m scripts.emotic.d9_learn_accept_fit --smoke
run_phase train -m scripts.emotic.d9_learn_accept_fit
run_phase smoke -m scripts.emotic.d9_learn_accept_eval val --smoke
run_phase val -m scripts.emotic.d9_learn_accept_eval val
run_phase test -m scripts.emotic.d9_learn_accept_eval test
echo "$(date -Is) complete"
