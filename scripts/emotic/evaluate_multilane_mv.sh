#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${PYTHON:-/opt/conda/envs/ddp/bin/python}
log=logs/multilane_mv/seed1
exec 8>"$log/eval.lock"
flock -n 8
trap 'echo "$?" > "$log/eval.status"' EXIT
echo running > "$log/eval.status"
date; git status -sb; git rev-parse HEAD
"$py" -m unittest discover -s tests -p 'test_multilane_mv*.py' -v
"$py" -u -m scripts.emotic.multilane_mv_eval references val
for view in person face; do
    CUDA_VISIBLE_DEVICES="${SMOKE_GPU:-3}" "$py" -u -m scripts.emotic.multilane_mv_eval "$view" val --smoke
done
echo "Preflight OK. Waiting for training."
while [[ $(cat "$log/train.status") == running ]]; do sleep 10; done
test "$(cat "$log/train.status")" = 0
for split in val test; do
    if [[ "$split" == val && -f output/multilane_mv/seed1/results/validation_seal.json ]]; then continue; fi
    date; echo "$split"
    pids=()
    for view in person face; do
        gpu=${BODY_GPU:-1}
        if [[ "$view" == face ]]; then gpu=${FACE_GPU:-2}; fi
        CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m scripts.emotic.multilane_mv_eval "$view" "$split" >> "$log/${split}_${view}.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if ((rc)); then exit "$rc"; fi
    "$py" -u -m scripts.emotic.multilane_mv_eval score "$split"
done
date
"$py" -u -m scripts.emotic.multilane_mv_bootstrap
date
