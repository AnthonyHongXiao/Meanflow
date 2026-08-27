#!/usr/bin/env bash
set -euo pipefail

: "${IMAGENET_LMDB:?Set IMAGENET_LMDB to the encoded ImageNet LMDB path}"

accelerate launch --num_processes=8 train_imagenet.py \
  --exp-name imagenet_ecmf_b4 \
  --output-dir work_dir \
  --data-dir "${IMAGENET_LMDB}" \
  --model SiT-B/4 \
  --resolution 256 \
  --batch-size 256 \
  --epochs 80 \
  --mixed-precision bf16 \
  --allow-tf32 \
  --fused-optimizer \
  --base-objective meanflow \
  --cfg-omega 3.0 \
  --cfg-kappa 0.0 \
  --time-mu -0.4 \
  --time-sigma 1.0 \
  --ratio-r-not-equal-t 0.25 \
  --adaptive-p 1.0 \
  --multilevel \
  --ref-probability 0.15 \
  --ref-warmup-steps 20000 \
  --ref-ramp-steps 20000 \
  --ref-weight 0.10 \
  --ref-min-gap 0.05 \
  --ref-gate soft \
  --ref-ratio-threshold 2.0 \
  --graph-refresh-steps 1000
