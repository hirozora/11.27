#!/usr/bin/env bash
set -euo pipefail
formal=$1
events=$2
pilot=$3
archive=$4
out=$5
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -Bu test_spatial.py --formal "$formal" --events "$events" > "$out/audit.log" 2>&1
views=(main lag)
arms=(team_joint team_joint_no_profile)
worker() {
    local gpu=$1 index
    for ((index=gpu; index<12; index+=4)); do
        python -Bu train_spatial.py --formal "$formal" --events "$events" --pilot "$pilot" --archive "$archive" --out "$out" --view "${views[index%2]}" --arm "${arms[index/2%2]}" --seed "$((20260715+index/4))" --device "cuda:$gpu"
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
python -Bu score_spatial.py --out "$out"
