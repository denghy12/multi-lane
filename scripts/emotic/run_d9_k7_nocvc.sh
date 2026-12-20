#!/usr/bin/env bash
# One original-held-out triplet per GPU, plus one all-TRAIN triplet on GPU 0.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
base=output/d9_k7_nocvc/seed1
log=logs/d9_k7_nocvc/seed1
mkdir -p "$base" "$log"
exec 9>"$log/lock"
flock -n 9
trap 'echo "$?" > "$log/exit.status"' EXIT
echo running > "$log/exit.status"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}
date; git rev-parse HEAD
for test in test_d9_vi_schedules test_d9_vi_repair test_d9_b_refine_gradient test_d9_k7_legacy test_d9_k7_nocvc; do
    "$py" -m unittest discover -s tests -p "$test.py" -v > "$log/$test.log" 2>&1
done
visual() {
    local gpu=$1
    shift
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m scripts.emotic.d9_stack_protocol b5nocvc "$@"
}
correct() {
    CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.emotic.d9_k7_legacy "$mode" "$@" --no-cvc
}
triplet() {
    local gpu=$1 name=full status depth
    local extra=() lookahead=12
    if (( gpu )); then lookahead=24; name=fold$((gpu-1)); extra=(--fold "$((gpu-1))"); fi
    if [[ ! -f "$out/branches/$name/training_complete.json" ]]; then
        for depth in "$lookahead" 3 0; do
            if visual "$gpu" train train --root "$out" --arm "$name" --mode "$mode" --prefetch "$depth"; then
                break
            else
                status=$?
                if [[ "$status" != 75 || "$depth" == 0 ]]; then return "$status"; fi
            fi
        done
    fi
    visual "$gpu" io --out "$out" --phase train "${extra[@]}"
    if (( gpu == 0 )); then visual 0 io --out "$out" --phase val; fi
}
for mode in smoke formal; do
    out=$base/b5nocvc/$mode
    logs=$log/$mode
    mkdir -p "$logs"
    echo "$(date) $mode partition"
    if [[ ! -f "$out/validation_seal.json" ]]; then
        visual 0 train partition --root "$out" --mode "$mode" > "$logs/partition.log" 2>&1
        echo "$(date) $mode train"
        pids=()
        for gpu in {0..7}; do
            triplet "$gpu" >> "$logs/gpu$gpu.log" 2>&1 &
            pids+=("$!")
        done
        status=0
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        if (( status )); then exit 1; fi
        echo "$(date) $mode visual reference"
        visual "" fusion --out "$out" --phase fit > "$logs/reference.log" 2>&1
        visual "" fusion --out "$out" --phase val >> "$logs/reference.log" 2>&1
    fi
    echo "$(date) $mode validation"
    correct val > "$logs/correction.log" 2>&1
    if [[ "$mode" == formal ]]; then
        echo "$(date) formal test"
        visual 0 io --out "$out" --phase test > "$logs/test.log" 2>&1
        visual "" fusion --out "$out" --phase test >> "$logs/test.log" 2>&1
        correct test >> "$logs/test.log" 2>&1
    fi
    echo "$(date) $mode complete"
done
