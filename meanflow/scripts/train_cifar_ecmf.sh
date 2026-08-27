#!/usr/bin/env bash
set -euo pipefail

accelerate launch --num_processes=8 train.py \
  --exp-name cifar_ecmf_u128 \
  --output-dir work_dir \
  --data-dir data/cifar \
  --resolution 32 \
  --batch-size 1024 \
  --learning-rate 0.0006 \
  --warmup-steps 10000 \
  --max-train-steps 800000 \
  --checkpointing-steps 10000 \
  --mixed-precision bf16 \
  --allow-tf32 \
  --channels-last \
  --fused-optimizer \
  --base-objective meanflow \
  --time-sampler logit_normal \
  --time-mu -2.0 \
  --time-sigma 2.0 \
  --ratio-r-not-equal-t 0.75 \
  --adaptive-p 0.75 \
  --multilevel \
  --ref-probability 0.15 \
  --ref-warmup-steps 20000 \
  --ref-ramp-steps 20000 \
  --ref-weight 0.10 \
  --ref-min-gap 0.05 \
  --ref-gate soft \
  --ref-ratio-threshold 2.0 \
  --graph-refresh-steps 1000
