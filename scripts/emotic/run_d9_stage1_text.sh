#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root=output/d9_stage1_text/seed1
log=logs/d9_stage1_text/seed1
mkdir -p "$log"
exec 9>"$log/.lock"
flock -n 9
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
trap 'echo "$?" > "$log/exit.status"' EXIT
"$py" -m unittest discover -s tests -p test_d9_stage1_refinement.py -v
for phase in smoke formal; do
    args=()
    micro=64
    if [[ "$phase" == smoke ]]; then args=(--smoke); micro=4; fi
    "$py" -u -m scripts.emotic.run_d9_relation_training --mode sample_full --protect-branches --branches-only \
        --stage1-text --precision bf16 --workers 2 --micro-batch-size "$micro" --output "$root/$phase/branches" "${args[@]}" > "$log/${phase}_train.log" 2>&1
    "$py" -u -m scripts.emotic.d9_stage1_text_eval val "${args[@]}" > "$log/${phase}_val.log" 2>&1
done
"$py" -u -m scripts.emotic.d9_stage1_text_eval test > "$log/formal_test.log" 2>&1
