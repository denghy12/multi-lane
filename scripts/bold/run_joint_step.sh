#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PATH=/opt/conda/envs/ddp/bin:$PATH CUDA_VISIBLE_DEVICES=-1 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
log=logs/bold_joint_step/seed1
out=output/bold_joint_step/seed1
mkdir -p "$log" "$out"
exec 9>"$log/lock"
flock -n 9
exec >>"$log/run.log" 2>&1
trap 'echo "$?" > "$log/status"; date' EXIT
echo running > "$log/status"
date
git rev-parse HEAD
python -m unittest discover -s tests -p 'test_bold_joint_step.py' -v
if [ ! -f "$out/selection.json" ];then
    python -u -m scripts.bold.joint_step smoke
    python -u -m scripts.bold.joint_step select
fi
if [ ! -f "$out/results.json" ];then
    python -u -m scripts.bold.joint_step validation
fi
