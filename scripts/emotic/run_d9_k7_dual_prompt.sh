#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(git rev-parse --show-toplevel)"
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
out=output/d9_k7_dual_prompt/seed1
log=logs/d9_k7_dual_prompt/seed1
mkdir -p "$out" "$log"
exec 9>"$out/queue.lock"
flock -n 9 || { echo "A dual-prompt worker already owns the queue"; exit 1; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
status() {
    local tmp="$out/queue_status.tmp"
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$$" "$(git rev-parse HEAD)" > "$tmp"
    mv "$tmp" "$out/queue_status.tsv"
    cat "$out/queue_status.tsv"
}
phase=preflight
trap 'code=$?; status "failed:$phase:$code"' ERR
run() { "$py" -u -m scripts.emotic.d9_k7_dual_prompt "$1"; }
wait_gpu() {
    local devices index uuid used apps
    phase="waiting_gpu_$1"
    status "$phase"
    while true; do
        if ! tmux has-session -t '=d9_fold468_formal_20261210' 2>/dev/null; then
            if devices=$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits) &&
               apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader); then
                while IFS=, read -r index uuid used; do
                    uuid="${uuid// /}"
                    if [[ "$used" =~ ^[[:space:]]*[0-9]+$ ]] && (( used < 1500 )) &&
                       ! grep -Fxq "$uuid" <<<"$apps"; then
                        export CUDA_VISIBLE_DEVICES="${index// /}"
                        return 0
                    fi
                done <<<"$devices"
            fi
        fi
        sleep 45
    done
}
status "$phase"
"$py" -m unittest discover -s tests -p test_d9_dual_prompt.py -v
"$py" -m unittest discover -s tests -p test_d9_b_refine_gradient.py -v
run preflight
if [[ ! -f "$out/validation_seal.json" ]]; then
    wait_gpu prepare
    for phase in prepare smoke val; do
        status "$phase:gpu$CUDA_VISIBLE_DEVICES"
        run "$phase" >"$log/$phase.log" 2>&1
    done
fi
if [[ ! -f "$out/test_summary.json" ]]; then
    wait_gpu test
fi
phase=test
status "$phase"
run test >"$log/test.log" 2>&1
status complete
