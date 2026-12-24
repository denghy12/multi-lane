#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PATH=/opt/conda/envs/ddp/bin:$PATH CUDA_VISIBLE_DEVICES=-1 PYTHONHASHSEED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
d=logs/bold_step_match/seed1
mkdir -p "$d" output/bold_step_match/seed1
exec 9>"$d/lock"
flock -n 9
exec >>"$d/run.log" 2>&1
trap 'echo "$?" > "$d/status"; date' EXIT
echo running > "$d/status"
date
git rev-parse HEAD
python -m unittest discover -s tests -p 'test_bold_step_match.py' -v
python -u -m scripts.bold.step_match smoke
python -u -m scripts.bold.step_match run
