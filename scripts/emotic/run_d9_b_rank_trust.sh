#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
out=output/d9_b_rank_trust/seed1
log=logs/d9_b_rank_trust/seed1
mkdir -p "$log"
exec 9>"$log/.pipeline.lock"
flock -n 9
for suite in test_d9_b_rank_rule test_d9_b_rank_eval test_d9_b_refine_gradient; do
    test -s "tests/$suite.py"
    "$py" -m unittest discover -s tests -p "$suite.py" -v >"$log/$suite.log" 2>&1
done
if [[ ! -s "$out/train/provenance.json" ]]; then
    "$py" -u -m scripts.emotic.d9_b_rank_train --seed 1 --output "$out/train" >"$log/train.log" 2>&1
fi
"$py" -u -m scripts.emotic.d9_b_rank_rule --train "$out/train" --seed 1 >"$log/rule.log" 2>&1
"$py" -u -m scripts.emotic.d9_b_rank_eval val --smoke >"$log/smoke.log" 2>&1
for split in val test; do
    "$py" -u -m scripts.emotic.d9_b_rank_eval "$split" >"$log/$split.log" 2>&1
done
echo 'Completed eight-stage seed 1 class-trust comparison'
