#!/usr/bin/env bash
set -euo pipefail
ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
RESULTS="$ROOT/work_dir"

common=(
  --output-dir "$RESULTS" --data-dir "$DATA" --resolution 32 --batch-size 128
  --learning-rate 0.0006 --warmup-steps 10 --max-train-steps 40
  --checkpointing-steps 40 --log-every 10 --num-workers 4
  --mixed-precision bf16 --allow-tf32 --channels-last --fused-optimizer
  --seed 123 --path-type linear --weighting adaptive
  --time-sampler logit_normal --time-mu -2.0 --time-sigma 2.0
  --ratio-r-not-equal-t 0.75 --adaptive-p 0.75 --base-objective meanflow
  --coupling ot --no-ot-normalize-cost --no-multilevel --no-drift-split
  --ema-decay 0.999 --teacher-ema-decay 0.999 --graph-refresh-steps 0
)

mkdir -p "$RESULTS/sanity_angular" "$RESULTS/sanity_split_fisher"

start2=$(date +%s)
CUDA_VISIBLE_DEVICES=2 "$PYTHON" "$ROOT/train.py" \
  --exp-name sanity_angular --coupling-cost angular "${common[@]}" \
  > "$RESULTS/sanity_angular/stdout.log" 2>&1 &
pid2=$!

start6=$(date +%s)
CUDA_VISIBLE_DEVICES=6 "$PYTHON" "$ROOT/train.py" \
  --exp-name sanity_split_fisher --coupling-cost split_fisher \
  --fisher-base-cost angular --fisher-warmup-steps 0 --fisher-ramp-steps 0 \
  --fisher-probability 0.25 --fisher-alpha 0.5 \
  --fisher-confidence-temperature 0.25 --fisher-feature-temperature 0.5 \
  --fisher-pool-size 8 --fisher-midpoint 0.5 \
  --fisher-consistency-weight 0.05 "${common[@]}" \
  > "$RESULTS/sanity_split_fisher/stdout.log" 2>&1 &
pid6=$!

wait "$pid2"
rc2=$?
end2=$(date +%s)
wait "$pid6"
rc6=$?
end6=$(date +%s)

echo "angular rc=$rc2 seconds=$((end2-start2))"
tail -n 4 "$RESULTS/sanity_angular/log.txt"
echo "split_fisher rc=$rc6 seconds=$((end6-start6))"
tail -n 4 "$RESULTS/sanity_split_fisher/log.txt"
