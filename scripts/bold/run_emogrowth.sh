#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
d=logs/bold_emogrowth/seed1
mkdir -p "$d"
exec 9>"$d/lock"
flock -n 9
exec >>"$d/run.log" 2>&1
trap 'echo "$?" > "$d/status"; date' EXIT
echo running > "$d/status"
date
git rev-parse HEAD
archive=../emotic_benchmark_runs/emogrowth_seed1_20261218
PYTHONPATH="$archive/code" EMOGROWTH_ROOT=../EmoGrowth-old python "$archive/test_emogrowth.py" -v
python -m scripts.bold.emogrowth audit
declare -A running=()
failed=0
wait_gpu() {
    while true; do
        for gpu in $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0<700 && $3+0<5 {print $1}'); do
            if [[ -n "${running[$gpu]:-}" ]]; then
                if kill -0 "${running[$gpu]}" 2>/dev/null; then continue; fi
                wait "${running[$gpu]}" || failed=1
                unset "running[$gpu]"
            fi
            return 0
        done
        sleep 15
    done
}
wait_gpu
echo "smoke on GPU $gpu"
CUDA_VISIBLE_DEVICES="$gpu" python -m scripts.bold.emogrowth b5c3 smoke
for protocol in b5c3 b10c4 b6c5 b8c6; do
    wait_gpu
    echo "$(date -Is) $protocol GPU $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" python -m scripts.bold.emogrowth "$protocol" formal >>"$d/$protocol.log" 2>&1 &
    running[$gpu]=$!
done
for pid in "${running[@]}"; do wait "$pid" || failed=1; done
test "$failed" = 0
python -m scripts.bold.emogrowth verify
