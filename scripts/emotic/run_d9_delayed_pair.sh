#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=/opt/conda/envs/ddp/bin:$PATH CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=output/d9_delayed_pair/seed1
logs=logs/d9_delayed_pair/seed1
args=()
if [[ ${1:-} == --joint ]]; then
    out=output/d9_delayed_joint/seed1
    logs=logs/d9_delayed_joint/seed1
    args=(--joint)
elif [[ $# != 0 ]]; then
    exit 2
fi
train_devices=${D9_TRAIN_GPUS:-0,1,2}
eval_devices=${D9_EVAL_GPUS:-0,1,2,3,4,5,6,7}
IFS=, read -ra train_cards <<< "$train_devices"
IFS=, read -ra eval_cards <<< "$eval_devices"
if [[ ${#train_cards[@]} == 1 ]]; then
    placement=single
elif [[ ${#train_cards[@]} == 3 ]]; then
    placement=split
else
    echo 'Provide one or three training GPUs' >&2
    exit 2
fi
eval_width=${#eval_cards[@]}
if ((eval_width>3)); then eval_width=3; fi
mkdir -p "$out" "$logs"
exec 9>"$out/.pipeline.lock"
flock -n 9
exec >>"$logs/pipeline.log" 2>&1
trap 'echo $? > "$out/pipeline_exit.status"' EXIT
echo running > "$out/pipeline_exit.status"
echo "start $(date -Is) $(git rev-parse HEAD)"
python -m unittest discover -s tests -p test_d9_delayed_pair.py -v
python -m unittest discover -s tests -p test_d9_gpu_batch_cache.py -v
if [[ ${1:-} == --joint ]]; then
    python -m unittest discover -s tests -p test_d9_delayed_joint.py -v
fi
for run in smoke formal; do
    if [[ $run == smoke ]]; then tasks=2; else tasks=8; fi
    if [[ -f "$out/$run/complete.json" ]]; then continue; fi
    echo "$run $(date -Is)"
    if [[ ! -f "$out/$run/training_complete.json" ]]; then
        CUDA_VISIBLE_DEVICES=$train_devices python -u -m scripts.emotic.d9_delayed_train "$run" "${args[@]}" --placement "$placement" >>"$logs/${run}_train.log" 2>&1
    fi
    for split in val test; do
        # The container has 4 GiB of shared memory for all DataLoader workers.
        for ((start=0;start<tasks;start+=eval_width)); do
            pids=()
            for ((t=start;t<tasks && t<start+eval_width;t++)); do
                CUDA_VISIBLE_DEVICES=${eval_cards[t % ${#eval_cards[@]}]} python -u -m scripts.emotic.d9_delayed_eval "$run" "$split" --task "$t" "${args[@]}" >>"$logs/${run}_${split}_$t.log" 2>&1 &
                pids+=($!)
            done
            failed=0
            for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
            [[ $failed == 0 ]]
        done
        python -m scripts.emotic.d9_delayed_eval "$run" "$split" "${args[@]}"
    done
done
echo "complete $(date -Is)"
