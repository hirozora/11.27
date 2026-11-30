#!/usr/bin/env bash
# From onball_participation: bash launch_formal.sh <fresh result directory>
set -euo pipefail
root=$1
mkdir "$root"
raw=../scene_regularity_release/data/raw
data=../scene_regularity_release/data/processed/England_nontest
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
pids=()
for track in native equal; do
    for view in main lag; do
        python -Bu build_formal.py --raw "$raw" --data "$data" --out "$root" --track "$track" --view "$view" > "$root/build_${track}_${view}.log" 2>&1 &
        pids+=("$!")
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
python -Bu audit_formal.py --root "$root" --raw "$raw" --data "$data" --device cuda:0 > "$root/audit.log" 2>&1
pids=()
for track in native equal; do
    for view in main lag; do
        bash run_formal.sh "$root" "$track" "$view" "${#pids[@]}" > "$root/worker_${track}_${view}.log" 2>&1 &
        pids+=("$!")
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
python -Bu formal_diagnostics.py --root "$root" --device cuda:0
python -Bu score_formal.py --root "$root" --split dev
