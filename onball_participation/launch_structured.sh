#!/usr/bin/env bash
set -euo pipefail
formal=$1
events=$2
out=$3
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -Bu test_structured.py --device cuda:0 --formal "$formal" --events "$events" > "$out/audit.log" 2>&1
arms=(anchor team_factor person_factor team_joint person_joint)
worker() {
    local gpu=$1 index seed arm
    for ((index=gpu;index<15;index+=4)); do
        seed=$((20260715+index/5))
        arm=${arms[index%5]}
        python -Bu structured_train.py --formal "$formal" --events "$events" --out "$out" --arm "$arm" --seed "$seed" --device "cuda:$gpu"
    done
}
pids=()
for gpu in 0 1 2 3; do
    worker "$gpu" > "$out/worker_$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0))
python -Bu structured_report.py --formal "$formal" --events "$events" --out "$out" --device cuda:0
