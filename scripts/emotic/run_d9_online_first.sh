#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=/opt/conda/envs/ddp/bin:$PATH CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=output/d9_online_first/seed1
logs=logs/d9_online_first/seed1
mkdir -p "$out" "$logs"
exec 9>"$out/.pipeline.lock"
flock -n 9
exec > >(tee -a "$logs/pipeline.log") 2>&1
trap 'echo $? > "$out/pipeline_exit.status"' EXIT
echo "start $(date -Is) $(git rev-parse HEAD)"
phase=${1:-execute}
if [[ "$phase" == execute ]]; then
  python -m unittest discover -s tests -p test_d9_online_first.py -v
  for mode in split single; do
    cards=0,1,2
    if [[ $mode == single ]]; then cards=3; fi
    (
      export CUDA_VISIBLE_DEVICES=$cards
      if [[ ! -f "$out/smoke_$mode/training_complete.json" ]]; then
        python -u -m scripts.emotic.d9_online_train smoke --placement "$mode"
      fi
      if [[ ! -f "$out/benchmark/$mode.json" ]]; then
        python -u -m scripts.emotic.d9_online_benchmark "$mode"
      fi
    ) > "$logs/check_$mode.log" 2>&1 &
    if [[ $mode == single ]]; then b=$!; else a=$!; fi
  done
  wait "$a"
  wait "$b"
  python -m scripts.emotic.d9_online_benchmark select
  CUDA_VISIBLE_DEVICES=3 python -m scripts.emotic.d9_online_smoke_verify &
  verify_pid=$!
  for split in val test; do
    for task in 0 1; do
      CUDA_VISIBLE_DEVICES=$((4+task)) python -m scripts.emotic.d9_online_eval "$split" --run smoke_single --task "$task" > "$logs/smoke_${split}_$task.log" 2>&1 &
      if [[ $task == 0 ]]; then a=$!; else b=$!; fi
    done
    wait "$a"
    wait "$b"
    python -m scripts.emotic.d9_online_eval "$split" --run smoke_single
  done
  wait "$verify_pid"
elif [[ "$phase" != resume ]]; then
  exit 2
fi
test -f "$out/no_gate_smoke_replay.json"
test -f "$out/smoke_single/complete.json"
place=$(python -c 'import json; print(json.load(open("output/d9_online_first/seed1/placement.json"))["placement"])')
cards=0,1,2
if [[ $place == single ]]; then cards=0; fi
echo "formal $(date -Is) placement=$place"
CUDA_VISIBLE_DEVICES=$cards python -u -m scripts.emotic.d9_online_train formal --placement "$place" > "$logs/formal_train.log" 2>&1 &
training=$!
# Keep the branch updates sequential. Score each newly published checkpoint on an independent GPU.
for task in {0..7}; do
  while [[ ! -s "$out/formal/compact_checkpoints/task$task.pth" ]]; do
    if ! kill -0 "$training" 2>/dev/null; then wait "$training"; test -s "$out/formal/compact_checkpoints/task$task.pth"; fi
    sleep 4
  done
  CUDA_VISIBLE_DEVICES=$((3+task%5)) python -u -m scripts.emotic.d9_online_eval val --task "$task" > "$logs/formal_val_$task.log" 2>&1 &
  jobs_val[$task]=$!
done
wait "$training"
for pid in "${jobs_val[@]}"; do wait "$pid"; done
python -m scripts.emotic.d9_online_eval val
for task in {0..7}; do
  CUDA_VISIBLE_DEVICES=$task python -u -m scripts.emotic.d9_online_eval test --task "$task" > "$logs/formal_test_$task.log" 2>&1 &
  jobs_test[$task]=$!
done
for pid in "${jobs_test[@]}"; do wait "$pid"; done
python -m scripts.emotic.d9_online_eval test
echo "complete $(date -Is)"
