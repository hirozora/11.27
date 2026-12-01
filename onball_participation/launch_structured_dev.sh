#!/usr/bin/env bash
set -euo pipefail
formal=$1
pilot=$2
events=$3
out=$4
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
for view in main lag; do
    python -Bu test_structured.py --formal "$formal" --events "$events" --device cuda:0 --view "$view" > "$out/audit_$view.log" 2>&1
done
arms=(team_joint team_factor team_joint_no_profile)
views=(main lag)
worker() {
    local gpu=$1 index seed arm view
    for ((index=gpu;index<18;index+=4)); do
        seed=$((20260715+index/6))
        arm=${arms[index%3]}
        view=${views[index/3%2]}
        python -Bu train_structured_dev.py --formal "$formal" --pilot "$pilot" --events "$events" --out "$out" --view "$view" --arm "$arm" --seed "$seed" --device "cuda:$gpu"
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
python -Bu score_structured_dev.py --formal "$formal" --events "$events" --out "$out" --device cuda:0
