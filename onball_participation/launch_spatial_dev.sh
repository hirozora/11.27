#!/usr/bin/env bash
set -euo pipefail
formal=$1
events=$2
internal=$3
coarse=$4
out=$5
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -Bu test_spatial.py --formal "$formal" --events "$events" --development > "$out/audit.log" 2>&1
views=(main lag)
worker() {
    local gpu=$1 index arm view seed
    for ((index=gpu; index<9; index+=4)); do
        if ((index<6)); then
            arm=team_joint
            view=${views[index%2]}
            seed=$((20260715+index/2))
        else
            arm=team_joint_no_profile
            view=main
            seed=$((20260715+index-6))
        fi
        python -Bu train_spatial_dev.py --formal "$formal" --events "$events" --internal "$internal" --out "$out" --arm "$arm" --view "$view" --seed "$seed" --device "cuda:$gpu"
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
python -Bu score_spatial_dev.py --formal "$formal" --coarse "$coarse" --out "$out"
