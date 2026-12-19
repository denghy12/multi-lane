#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
P=/opt/conda/envs/ddp/bin/python
L=logs/d9_fold_fair/seed1
O=output/d9_fold_fair/seed1
mkdir -p "$L" "$O"
phase="${1:-train}"
exec 9>"$L/$phase.lock"
flock -n 9 || exit 10
exec >> "$L/$phase.log" 2>&1
trap 'echo "$?" > "$L/$phase.exit"' EXIT
echo running >"$L/$phase.exit"
date -Is
git rev-parse HEAD
case "$phase" in
  audit) CUDA_VISIBLE_DEVICES="" "$P" -u -m scripts.emotic.d9_fair_partition ;;
  check)
    for f in {0..6}; do CUDA_VISIBLE_DEVICES="" "$P" -u -m scripts.emotic.d9_fair_train online "$f" 0 --adopt; done
    echo checking >"$L/smoke.status"
    for item in 'random 0 0' 'online 0 1'; do
      until gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2>10500 && !n++ {print $1}')" && test -n "$gpu"; do sleep 10; done
      CUDA_VISIBLE_DEVICES="$gpu" "$P" -u -m scripts.emotic.d9_fair_train $item --smoke
    done
    echo ok >"$L/smoke.status" ;;
  pixels) CUDA_VISIBLE_DEVICES="" "$P" -u -m scripts.emotic.d9_fair_pixels ;;
  teacher) CUDA_VISIBLE_DEVICES="" "$P" -u -m scripts.emotic.d9_fair_teacher ;;
  finish) "$P" -u -m scripts.emotic.d9_fair_finish ;;
  replay) CUDA_VISIBLE_DEVICES="" "$P" -u -m scripts.emotic.d9_fair_eval replay ;;
  train) "$P" -u -m scripts.emotic.d9_fair_queue ;;
  *) exit 2 ;;
esac
date -Is
