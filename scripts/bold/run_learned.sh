#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
d=logs/bold_learned/seed1
q=output/bold_learned/seed1
mkdir -p "$d" "$q"
exec 9>"$d/run.lock"
flock -n 9
phase=$1
echo running > "$d/$phase.status"
trap 'echo "$?" > "$d/$phase.status"' EXIT
date
git rev-parse HEAD
case "$phase" in
    text)
        export CUDA_VISIBLE_DEVICES=""
        "$py" -m unittest discover -s tests -p test_bold_learned.py -v
        "$py" -u -m scripts.bold.learned smoke
        "$py" -u -m scripts.bold.learned text
        ;;
    gate)
        test -s "$q/text_selection.json"
        CUDA_VISIBLE_DEVICES=0 "$py" -u -m scripts.bold.learned_gate --smoke
        pids=()
        for gpu in {0..7}; do
            CUDA_VISIBLE_DEVICES=$gpu "$py" -u -m scripts.bold.learned_gate --rank "$gpu" >>"$d/gpu$gpu.log" 2>&1 &
            pids+=("$!")
        done
        status=0
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        if ((status)); then exit 1; fi
        CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.bold.learned select_gate
        ;;
    final)
        export CUDA_VISIBLE_DEVICES=""
        "$py" -u -m scripts.bold.learned_report
        ;;
    *) exit 2 ;;
esac
date
