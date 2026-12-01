#!/usr/bin/env bash
set -euo pipefail
formal=$1
events=$2
archive=$3
out=$4
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -Bu test_relations.py --formal "$formal" --events "$events" > "$out/audit.log" 2>&1
args=(--formal "$formal" --events "$events" --archive "$archive" --out "$out")
run_mode() {
    local mode=$1 gpu=$2 view seed
    for seed in 20260715 20260716 20260717; do
        for view in main lag; do
            python -Bu train_relations.py "${args[@]}" --mode "$mode" --device "cuda:$gpu" --view "$view" --seed "$seed"
        done
    done
}
modes=(center history candidate both)
pids=()
for gpu in 0 1 2 3; do
    run_mode "${modes[gpu]}" "$gpu" > "$out/${modes[gpu]}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0))
run_mode replay 0
python -Bu score_relations.py --out "$out"
