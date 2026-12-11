#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_k7_consistent_two/seed1
mkdir -p "$log"
exec 9>"$log/.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
run() { CUDA_VISIBLE_DEVICES= "$py" -u -m scripts.emotic.d9_k7_consistent "$@"; }
join_jobs() {
    local rc=0
    for pid in "$@"; do wait "$pid" || rc=1; done
    return "$rc"
}
"$py" -m unittest discover -s tests -p test_d9_b_refine_gradient.py -v >"$log/gradients.log" 2>&1
for family in soft hard; do
    run fit --task 1 --smoke --family "$family" >"$log/${family}_smoke_fit.log" 2>&1
done
for start in 0 4; do
    jobs=()
    for family in soft hard; do
        for ((task=start; task<start+4; ++task)); do
            run fit --task "$task" --family "$family" >"$log/${family}_fit$task.log" 2>&1 &
            jobs+=("$!")
        done
    done
    join_jobs "${jobs[@]}"
done
for phase in smoke val test; do
    jobs=()
    args=("$phase")
    if [[ "$phase" == smoke ]]; then args=(val --smoke); fi
    for family in soft hard; do
        run "${args[@]}" --family "$family" >"$log/${family}_$phase.log" 2>&1 &
        jobs+=("$!")
    done
    join_jobs "${jobs[@]}"
done
jobs=()
for task in {0..7}; do
    (
        export CUDA_VISIBLE_DEVICES="$task"
        for family in soft hard; do
            "$py" -u -m scripts.emotic.d9_k7_consistent_gpu "$task" --family "$family"
        done
    ) >"$log/gpu$task.log" 2>&1 &
    jobs+=("$!")
done
join_jobs "${jobs[@]}"
echo 'Both eight-task evaluations and GPU audits complete'
