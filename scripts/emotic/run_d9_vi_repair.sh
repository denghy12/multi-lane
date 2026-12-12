#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
log=logs/d9_vi_repair/seed1
out=output/d9_vi_repair/seed1
mkdir -p "$log"
exec 9>"$log/pipeline.lock"
flock -n 9
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
capture() { "$py" -u -m scripts.emotic.d9_vi_repair_capture "$@"; }
teacher() { "$py" -u -m scripts.emotic.d9_vi_repair_teacher "$@"; }
evaluate() { CUDA_VISIBLE_DEVICES= "$py" -u -m scripts.emotic.d9_vi_repair "$@"; }
trap 'echo "$?" > "$log/exit.status"' EXIT
echo running > "$log/exit.status"
date
git rev-parse HEAD
"$py" -m unittest discover -s tests -p test_d9_vi_repair.py -v >"$log/test_teacher.log" 2>&1
"$py" -m unittest discover -s tests -p test_d9_b_refine_gradient.py -v >"$log/test_gradient.log" 2>&1

# Optional handoff from an already running initial capture or teacher job.
# All cached records are checked again on entry to the next phase.
run_crops() {
    while tmux has-session -t '=vi_repair_crops' 2>/dev/null; do sleep 5; done
    capture train --smoke >>"$log/capture_smoke.log" 2>&1
    capture train --workers 10 --threads 4 >>"$log/capture_train.log" 2>&1
    capture val --workers 6 --threads 4 >>"$log/capture_val.log" 2>&1
    teacher local --workers 16 >>"$log/local.log" 2>&1
    evaluate gates --arms F G H --workers 12 >>"$log/local_gates.log" 2>&1
}
run_full() {
    while tmux has-session -t '=vi_repair_full' 2>/dev/null; do sleep 5; done
    if [[ ! -f "$out/teachers/cohort7.npz" ]]; then
        teacher prepare >>"$log/prepare.log" 2>&1
    fi
    teacher smoke >>"$log/smoke_teacher.log" 2>&1
    teacher full --workers 10 >>"$log/full.log" 2>&1
    evaluate gate_smoke >>"$log/gate_smoke.log" 2>&1
    evaluate gates --arms C D E --workers 12 >>"$log/full_gates.log" 2>&1
}
run_crops &
crop_job=$!
run_full &
full_job=$!
status=0
wait "$crop_job" || status=1
wait "$full_job" || status=1
((status == 0))
date
evaluate val_smoke >>"$log/val_smoke.log" 2>&1
evaluate val >>"$log/val.log" 2>&1
capture test --workers 10 --threads 4 >>"$log/capture_test.log" 2>&1
evaluate test >>"$log/test.log" 2>&1
date
echo "Finished eight stages, Validation and Test"
