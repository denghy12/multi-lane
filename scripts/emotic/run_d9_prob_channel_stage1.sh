#!/usr/bin/env bash
# From a fresh experiment worktree. Historical inputs provide counts and hashes only.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
base=output/d9_prob_channel/seed1
logs=logs/d9_prob_channel/seed1
ref=../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118
mkdir -p "$logs"
for phase in smoke formal; do
    flags=()
    micro=64
    if [[ "$phase" == smoke ]]; then
        flags+=(--smoke)
        micro=4
    fi
    dest="$base/$phase/branches"
    "$py" -u -m scripts.emotic.run_d9_relation_training --mode sample_holdout --protect-branches --branches-only \
        --output "$dest" --precision bf16 --micro-batch-size "$micro" --workers 2 --stop-after-task 0 \
        --equal-updates-reference "$ref/sample_full" --equal-updates-holdout "$ref/sample_holdout" \
        "${flags[@]}" > "$logs/branches_$phase.log" 2>&1 &
    child=$!
    echo "$child" > "$logs/branches_$phase.pid"
    wait "$child"
    test -s "$dest/compact_checkpoints/task0.pth"
done
