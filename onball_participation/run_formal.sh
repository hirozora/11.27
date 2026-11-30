#!/usr/bin/env bash
# One worker per track and delivery view. Run from onball_participation.
set -euo pipefail
root=$1
track=$2
view=$3
export CUDA_VISIBLE_DEVICES=$4 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
data=$root/$track/$view
run=$root/runs/$track/$view
mkdir -p "$run"
for seed in 20260715 20260716 20260717; do
    python -Bu formal_upstream.py --data "$data" --out "$run/upstream_$seed" --seed "$seed" --device cuda
    for arm in player seq seq_person nm nm_person lem lem_person role constant anonymous pilot uniform; do
        python -Bu formal_train.py --data "$data" --weights "$run/upstream_$seed" --out "$run/${arm}_$seed" --arm "$arm" --seed "$seed" --device cuda --track "$track"
    done
done
