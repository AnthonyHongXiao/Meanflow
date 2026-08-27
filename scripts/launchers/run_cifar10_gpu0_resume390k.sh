#!/usr/bin/env bash
set -euo pipefail

cd /18T/ahong/MeanFlow-cifar10

# Resume the same experiment on physical GPU 0. With one process, batch-size
# 128 remains the same global/effective batch used by the prior run.
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

exec /18T/ahong/MeanFlow/.venv/bin/accelerate launch \
  --num_processes=1 \
  --num_machines=1 \
  --mixed_precision=bf16 \
  --dynamo_backend=no \
  train.py \
  --exp-name cifar_unet_single_h100_b128 \
  --output-dir /18T/ahong/MeanFlow-cifar10/work_dir \
  --data-dir /18T/ahong/MeanFlow-cifar10/data/cifar \
  --resolution 32 \
  --batch-size 128 \
  --gradient-accumulation-steps 1 \
  --learning-rate 0.0006 \
  --warmup-steps 10000 \
  --allow-tf32 \
  --mixed-precision bf16 \
  --channels-last \
  --fused-optimizer \
  --epochs 19200 \
  --max-train-steps 800000 \
  --checkpointing-steps 10000 \
  --resume-step 390000 \
  --log-every 100 \
  --num-workers 8 \
  --path-type linear \
  --weighting adaptive \
  --time-sampler logit_normal \
  --time-mu -2.0 \
  --time-sigma 2.0 \
  --ratio-r-not-equal-t 0.75 \
  --adaptive-p 0.75
