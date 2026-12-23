#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/mv_scene_head/seed1
out=output/mv_scene_head/seed1
mkdir -p "$log" "$out"
exec 8>"$log/evaluation.lock"
flock -n 8
test ! -f "$out/summary.csv" || { echo "Already evaluated"; exit 2; }
trap 'echo "$?" > "$log/exit.status"' EXIT
echo running > "$log/exit.status"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
date; git status -sb; git rev-parse HEAD
"$py" -m unittest discover -s tests -p 'test_multilane_mv*.py' -v
run() {
    CUDA_VISIBLE_DEVICES="$2" "$py" -u -m scripts.emotic.mv_scene_head "$@"
}
run val 7 --smoke
echo 'Smoke passed'
for split in val test; do
    pids=()
    for task in {0..7}; do
        run "$split" "$task" > "$log/$split-$task.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if ((rc)); then echo "Failed $split"; exit 1; fi
    "$py" -u -m scripts.emotic.mv_scene_head "$split"
    date
done
