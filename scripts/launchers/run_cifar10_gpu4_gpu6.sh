#!/usr/bin/env bash
set -euo pipefail

cd /18T/ahong/MeanFlow-cifar10

# Two-process DDP on physical GPUs 4 and 6. train.py treats BATCH_SIZE as the
# global batch, so each process receives 64 samples when BATCH_SIZE=128.
GPU_IDS="${GPU_IDS:-4,6}"
BATCH_SIZE="${BATCH_SIZE:-128}"
MAX_STEPS="${MAX_STEPS:-800000}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-10000}"
RESUME_STEP="${RESUME_STEP:-150000}"
EXP_NAME="${EXP_NAME:-cifar_unet_single_h100_b128}"

export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

exec /18T/ahong/MeanFlow/.venv/bin/accelerate launch \
  --num_processes=2 \
  --num_machines=1 \
  --mixed_precision=bf16 \
  --dynamo_backend=no \
  train.py \
  --exp-name "$EXP_NAME" \
  --output-dir /18T/ahong/MeanFlow-cifar10/work_dir \
  --data-dir /18T/ahong/MeanFlow-cifar10/data/cifar \
  --resolution 32 \
  --batch-size "$BATCH_SIZE" \
  --gradient-accumulation-steps 1 \
  --learning-rate 0.0006 \
  --warmup-steps 10000 \
  --allow-tf32 \
  --mixed-precision bf16 \
  --channels-last \
  --fused-optimizer \
  --epochs 19200 \
  --max-train-steps "$MAX_STEPS" \
  --checkpointing-steps "$CHECKPOINT_STEPS" \
  --resume-step "$RESUME_STEP" \
  --log-every 100 \
  --num-workers 8 \
  --path-type linear \
  --weighting adaptive \
  --time-sampler logit_normal \
  --time-mu -2.0 \
  --time-sigma 2.0 \
  --ratio-r-not-equal-t 0.75 \
  --adaptive-p 0.75
