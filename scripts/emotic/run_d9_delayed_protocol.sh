#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
protocol=${1:?expected b10c4 or b4c2}
case "$protocol" in
    b10c4) cards=0,1,2; test_cards=(0 1 2 6); tasks=5; val_card=6 ;;
    b4c2) cards=3,4,5; test_cards=(3 4 5 7); tasks=12; val_card=7 ;;
    *) exit 2 ;;
esac
export PATH=/opt/conda/envs/ddp/bin:$PATH CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=output/d9_delayed_protocols/$protocol/seed1
logs=logs/d9_delayed_protocols/$protocol/seed1
mkdir -p "$out" "$logs"
exec 9>"$out/.pipeline.lock"
flock -n 9
exec >>"$logs/pipeline.log" 2>&1
trap 'echo $? > "$out/pipeline_exit.status"' EXIT
echo running > "$out/pipeline_exit.status"
echo "start $(date -Is) $(git rev-parse HEAD) $protocol"
python -m unittest discover -s tests -p test_d9_delayed_pair.py -v
python -m unittest discover -s tests -p test_d9_gpu_batch_cache.py -v
python -m unittest discover -s tests -p test_d9_delayed_protocols.py -v
for run in smoke formal; do
    if [[ -s "$out/$run/complete.json" ]]; then continue; fi
    total=$tasks
    if [[ $run == smoke ]]; then total=2; fi
    echo "$run $(date -Is)"
    CUDA_VISIBLE_DEVICES=$cards python -u -m scripts.emotic.d9_delayed_train "$run" --protocol "$protocol" >>"$logs/${run}_train.log" 2>&1 &
    trainer=$!
    for ((t=0;t<total;t++)); do
        while [[ ! -s "$out/$run/compact_checkpoints/task$t.pth" ]]; do
            if ! kill -0 "$trainer" 2>/dev/null; then
                wait "$trainer"
                test -s "$out/$run/compact_checkpoints/task$t.pth"
            fi
            sleep 3
        done
        CUDA_VISIBLE_DEVICES=$val_card python -u -m scripts.emotic.d9_delayed_eval "$run" val --task "$t" --protocol "$protocol" >>"$logs/${run}_val_$t.log" 2>&1
    done
    wait "$trainer"
    python -m scripts.emotic.d9_delayed_eval "$run" val --protocol "$protocol"
    for ((start=0;start<total;start+=4)); do
        pids=()
        for ((t=start;t<total && t<start+4;t++)); do
            CUDA_VISIBLE_DEVICES=${test_cards[t%4]} python -u -m scripts.emotic.d9_delayed_eval "$run" test --task "$t" --protocol "$protocol" >>"$logs/${run}_test_$t.log" 2>&1 &
            pids+=($!)
        done
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        [[ $failed == 0 ]]
    done
    python -m scripts.emotic.d9_delayed_eval "$run" test --protocol "$protocol"
done
echo "complete $(date -Is)"
