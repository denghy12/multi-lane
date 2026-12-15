#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
log=logs/d9_eight_factors/seed1
out=output/d9_eight_factors/seed1
mkdir -p "$log" "$out"
exec 9>"$out/pipeline.lock"
flock -n 9
trap 'rc=$?; echo "$rc" > "$log/exit.status"; echo "exit $rc $(date -Is)"' EXIT
echo "begin $(date -Is) $(git rev-parse HEAD)"
arms=(000 100 110 111 001 010 011 101 archive)
for phase in smoke formal; do
    mkdir -p "$log/$phase"
    pids=()
    for gpu in {0..7}; do
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if ((free<11000)); then echo "GPU $gpu has only $free MiB free"; exit 1; fi
    done
    for i in "${!arms[@]}"; do
        arm=${arms[$i]}
        CUDA_VISIBLE_DEVICES=$((i%8)) "$py" -u -m scripts.emotic.d9_eight_factors "$phase" "$arm" >> "$log/$phase/$arm.log" 2>&1 &
        pids+=("$!")
    done
    echo "$phase started $(date -Is) ${pids[*]}"
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    if ((fail)); then echo "failed $phase"; exit 1; fi
    if [[ "$phase" == formal ]]; then
        CUDA_VISIBLE_DEVICES=0 "$py" -m scripts.emotic.d9_eight_check_readout
        CUDA_VISIBLE_DEVICES=0 "$py" -m scripts.emotic.d9_eight_check_archive
    fi
    "$py" -m scripts.emotic.summarize_d9_eight_factors "$phase"
    echo "$phase passed $(date -Is)"
done
