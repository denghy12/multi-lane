#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=/opt/conda/envs/ddp/bin:$PATH CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
out=output/d9_tanh_ablation/seed1
logs=logs/d9_tanh_ablation/seed1
mkdir -p "$out" "$logs"
exec 9>"$out/.pipeline.lock"
flock -n 9
exec >>"$logs/pipeline.log" 2>&1
trap 'echo $? > "$out/pipeline_exit.status"' EXIT
echo running > "$out/pipeline_exit.status"
echo "start $(date -Is) $(git rev-parse HEAD)"
python -u -m scripts.emotic.d9_tanh_ablation fit --task 6 >>"$logs/task6.log" 2>&1
for pair in '0 3' '1 4' '2 5' '7'; do
    pids=()
    for task in $pair; do
        python -u -m scripts.emotic.d9_tanh_ablation fit --task "$task" >>"$logs/task$task.log" 2>&1 &
        pids+=($!)
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [[ $failed == 0 ]]
done
python -m scripts.emotic.d9_tanh_ablation val
python -m scripts.emotic.d9_tanh_ablation test
echo "complete $(date -Is)"
