#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
protocol=${1:?expected b10c4 or b4c2}
case "$protocol" in
    b10c4) cards=(0 1 2 3) ;;
    b4c2) cards=(4 5 6 7) ;;
    *) echo "Unknown protocol $protocol" >&2; exit 2 ;;
esac
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1
py="${D9_PYTHON:-/opt/conda/envs/ddp/bin/python}"
base="output/d9_oof_cocoer_protocols/$protocol/seed1"
log="logs/d9_oof_cocoer_protocols/$protocol/seed1"
mkdir -p "$base" "$log"
exec 9>"$base/.pipeline.lock"
flock -n 9 || { echo "$protocol is already running" >&2; exit 2; }
exec >>"$log/pipeline.log" 2>&1
record() { echo "$(date -Is) $*" | tee "$base/pipeline.status"; }
trap 'rc=$?; if ((rc != 0)); then record "failed: $phase (exit $rc), see $log"; fi' EXIT
phase=init
echo "pid=$$ protocol=$protocol code=$(git rev-parse HEAD) devices=${cards[*]}"
run=( "$py" -u -m scripts.emotic.d9_stack_protocol "$protocol" )
arms=(full fold0 fold1 fold2 fold3 fold4)
arm_job() {
    local gpu=$1 arm=$2 operation=$3
    local -a opts=()
    export CUDA_VISIBLE_DEVICES="$gpu"
    echo "$(date -Is) GPU $gpu $mode $operation $arm"
    if [[ $operation == train ]]; then
        "${run[@]}" train train --root "$out" --mode "$mode" --arm "$arm" --workers 1
    else
        if [[ $arm != full ]]; then opts+=(--fold "${arm#fold}"); fi
        "${run[@]}" io train --out "$out" --workers 1 --batch-size 32 "${opts[@]}"
    fi
}
parallel_arms() {
    local operation=$1 idx slot rc=0 arm pid
    local -a jobs=()
    for slot in "${!cards[@]}"; do
        (
            for ((idx=slot; idx<${#arms[@]}; idx+=${#cards[@]})); do
                arm=${arms[idx]}
                if [[ $operation == train && ${D9_RESUME_FORMAL_TAIL:-0} == 1 && -s "$out/branches/$arm/training_complete.json" ]]; then
                    continue
                fi
                arm_job "${cards[slot]}" "$arm" "$operation" >> "$log/${mode}_${operation}_${arm}.log" 2>&1
            done
        ) &
        jobs+=("$!")
    done
    for pid in "${jobs[@]}"; do
        wait "$pid" || rc=1
    done
    return "$rc"
}
modes=(smoke formal)
if [[ ${D9_RESUME_FORMAL_TAIL:-0} == 1 ]]; then
    test -s "$base/smoke/validation_seal.json"
    test -s "$base/formal/folds.json"
    modes=(formal)
fi
for mode in "${modes[@]}"; do
    out="$base/$mode"
    opts=()
    if [[ $mode == smoke ]]; then opts+=(--smoke); fi
    if [[ ${D9_RESUME_FORMAL_TAIL:-0} != 1 ]]; then
        phase="$mode partition"; record "$phase"
        "${run[@]}" train partition --root "$out" --mode "$mode" > "$log/${mode}_partition.log" 2>&1
    fi
    phase="$mode stage1"; record "$phase"
    parallel_arms train
    phase="$mode train CLS"; record "$phase"
    parallel_arms capture
    phase="$mode teacher and OOF gate"; record "$phase"
    "${run[@]}" io teacher --out "$out" > "$log/${mode}_teacher.log" 2>&1
    "${run[@]}" fusion fit --out "$out" "${opts[@]}" > "$log/${mode}_fit.log" 2>&1
    phase="$mode Validation"; record "$phase"
    CUDA_VISIBLE_DEVICES=${cards[0]} "${run[@]}" io val --out "$out" --workers 1 --batch-size 32 > "$log/${mode}_capture_val.log" 2>&1
    "${run[@]}" fusion val --out "$out" "${opts[@]}" > "$log/${mode}_val.log" 2>&1
    test -s "$out/validation_seal.json"
    if [[ $mode == formal ]]; then
        phase="formal Test"; record "$phase"
        CUDA_VISIBLE_DEVICES=${cards[0]} "${run[@]}" io test --out "$out" --workers 1 --batch-size 32 > "$log/formal_capture_test.log" 2>&1
        "${run[@]}" fusion test --out "$out" > "$log/formal_test.log" 2>&1
    fi
done
phase=complete
record "$phase"
