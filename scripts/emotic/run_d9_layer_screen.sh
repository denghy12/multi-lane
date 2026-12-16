#!/usr/bin/env bash
# Run at the root of an isolated sibling worktree. Validation only.
set -euo pipefail
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
root=output/d9_layer_screen/seed1
logs=logs/d9_layer_screen/seed1
mkdir -p "$logs" "$root"
exec 9>"$root/driver.lock"
flock -n 9 || { echo 'Another Fold 0 screen is active'; exit 1; }
stamp=$(date +%Y%m%d_%H%M%S)
echo "start $stamp $(git rev-parse HEAD) driver=$$"
run_one() {
    local arm=$1 gpu=$2 action=$3 free
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 9000 )); then
        echo "GPU $gpu free ${free} MiB below shared start threshold for $arm"
        return 1
    fi
    echo "$(date -Is) $arm $action GPU $gpu free=$free"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u -m scripts.emotic.d9_layer_screen "$arm" "$action"
}
arms=(A0 A1 A2 C0 Base C3 C1 C2)
for gpu in "${!arms[@]}"; do
    arm=${arms[gpu]}
    if [[ ! -e "$root/smoke/$arm.json" ]]; then
        run_one "$arm" "$gpu" smoke > "$logs/$arm.$stamp.smoke.log" 2>&1
    fi
done
declare -A pids
launch() {
    local arm=$1 gpu=$2 log="$logs/$1.$stamp.log"
    run_one "$arm" "$gpu" run >"$log" 2>&1 &
    pids[$arm]=$!
    echo "$(date -Is) launched $arm gpu=$gpu worker=$! log=$log"
}
launch Base 4
while [[ ! -f "$root/Base/replay.json" ]]; do
    if ! kill -0 "${pids[Base]}" 2>/dev/null; then
        tail -30 "$logs/Base.$stamp.log"
        exit 1
    fi
    sleep 3
done
for gpu in "${!arms[@]}"; do
    arm=${arms[gpu]}
    if [[ "$arm" == Base ]]; then continue; fi
    if [[ -f "$root/$arm/validation.json" ]]; then continue; fi
    launch "$arm" "$gpu"
    sleep 1
done
failed=0
for arm in "${!pids[@]}"; do
    if ! wait "${pids[$arm]}"; then
        echo "$arm failed"
        tail -30 "$logs/$arm.$stamp.log"
        failed=1
    fi
done
if (( failed )); then exit 1; fi
CUDA_VISIBLE_DEVICES="" "$PYTHON" -u -m scripts.emotic.d9_layer_screen_eval
echo "complete $(date -Is)"
