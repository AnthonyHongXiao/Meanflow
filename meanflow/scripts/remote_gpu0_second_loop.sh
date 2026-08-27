#!/usr/bin/env bash
set -euo pipefail

ROOT=/18T/ahong/ECMeanFlow
ACCELERATE=/18T/ahong/MeanFlow/.venv/bin/accelerate
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
BASE_CKPT=/18T/ahong/MeanFlow-cifar10/work_dir/cifar_unet_single_h100_b128/checkpoints/0800000.pt
RESULTS="$ROOT/work_dir"
EVAL_ROOT="$ROOT/eval_10k"
STATUS="$ROOT/gpu0_loop_status.log"

export CUDA_VISIBLE_DEVICES=0
export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
}

train_variant() {
  local experiment=$1
  shift
  local checkpoint_dir="$RESULTS/$experiment/checkpoints"
  mkdir -p "$checkpoint_dir"
  ln -sfn "$BASE_CKPT" "$checkpoint_dir/0800000.pt"
  local start
  start=$(date +%s)
  timeout --signal=TERM 6600 "$ACCELERATE" launch \
    --num_processes=1 \
    --num_machines=1 \
    --mixed_precision=bf16 \
    --dynamo_backend=no \
    "$ROOT/train.py" \
    --exp-name "$experiment" \
    --output-dir "$RESULTS" \
    --data-dir "$DATA" \
    --resolution 32 \
    --batch-size 128 \
    --learning-rate 0.0006 \
    --warmup-steps 10000 \
    --allow-tf32 \
    --mixed-precision bf16 \
    --channels-last \
    --fused-optimizer \
    --epochs 19200 \
    --max-train-steps 805000 \
    --checkpointing-steps 1000000 \
    --save-final \
    --resume-step 800000 \
    --log-every 100 \
    --num-workers 8 \
    --path-type linear \
    --weighting adaptive \
    --time-sampler logit_normal \
    --time-mu -2.0 \
    --time-sigma 2.0 \
    --ratio-r-not-equal-t 0.75 \
    --adaptive-p 0.75 \
    "$@"
  local end
  end=$(date +%s)
  echo "$(timestamp) training $experiment complete seconds=$((end-start))" >> "$STATUS"
}

evaluate_checkpoint() {
  local label=$1
  local checkpoint=$2
  local destination="$EVAL_ROOT/$label"
  mkdir -p "$destination"
  timeout --signal=TERM 1800 "$TORCHRUN" --standalone --nproc_per_node=1 \
    "$ROOT/evaluate.py" \
    --ckpt "$checkpoint" \
    --sample-dir "$destination" \
    --per-proc-batch-size 256 \
    --num-fid-samples 10000 \
    --num-steps 1 \
    --reuse-existing-samples \
    --compute-metrics
  find "$destination" -type f -name metrics.json -print -exec cat {} \; >> "$STATUS"
}

echo "$(timestamp) starting matched MeanFlow-only 5000-step control" >> "$STATUS"
train_variant mf_control_5000step --no-multilevel
echo "$(timestamp) evaluating matched MeanFlow-only control" >> "$STATUS"
evaluate_checkpoint control805k "$RESULTS/mf_control_5000step/checkpoints/0805000.pt"

echo "$(timestamp) starting revised hard-trust ECMeanFlow" >> "$STATUS"
train_variant ecmf_hard_p015_5000step \
  --multilevel \
  --ref-probability 0.15 \
  --ref-warmup-steps 800000 \
  --ref-ramp-steps 1000 \
  --ref-weight 0.10 \
  --ref-min-gap 0.05 \
  --ref-gate hard \
  --ref-ratio-threshold 2.0 \
  --graph-refresh-steps 1000
echo "$(timestamp) evaluating revised hard-trust ECMeanFlow" >> "$STATUS"
evaluate_checkpoint hard805k "$RESULTS/ecmf_hard_p015_5000step/checkpoints/0805000.pt"

echo "$(timestamp) matched control and revised experiment complete" >> "$STATUS"
