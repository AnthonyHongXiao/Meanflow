#!/usr/bin/env bash
set -euo pipefail

ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
ACCELERATE=/18T/ahong/MeanFlow/.venv/bin/accelerate
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
BASE_CKPT=/18T/ahong/MeanFlow-cifar10/work_dir/cifar_unet_single_h100_b128/checkpoints/0800000.pt
RESULTS="$ROOT/work_dir"
STATUS="$ROOT/gpu0_loop_status.log"

export CUDA_VISIBLE_DEVICES=0
export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

mkdir -p "$RESULTS" "$TMPDIR"

timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
}

gpu0_compute_pids() {
  nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits \
    | sed '/^[[:space:]]*$/d'
}

echo "$(timestamp) waiting for GPU 0" >> "$STATUS"
while [ -n "$(gpu0_compute_pids)" ]; do
  sleep 60
done
echo "$(timestamp) GPU 0 available; starting benchmarks" >> "$STATUS"

prepare_resume() {
  local experiment=$1
  mkdir -p "$RESULTS/$experiment/checkpoints"
  ln -sfn "$BASE_CKPT" "$RESULTS/$experiment/checkpoints/0800000.pt"
}

run_benchmark() {
  local experiment=$1
  shift
  prepare_resume "$experiment"
  local start end
  start=$(date +%s)
  "$ACCELERATE" launch \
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
    --max-train-steps 800200 \
    --checkpointing-steps 1000000 \
    --no-save-final \
    --resume-step 800000 \
    --log-every 20 \
    --num-workers 8 \
    --path-type linear \
    --weighting adaptive \
    --time-sampler logit_normal \
    --time-mu -2.0 \
    --time-sigma 2.0 \
    --ratio-r-not-equal-t 0.75 \
    --adaptive-p 0.75 \
    "$@"
  end=$(date +%s)
  echo "$(timestamp) $experiment seconds=$((end-start)) steps=200" >> "$STATUS"
}

cd "$ROOT"
run_benchmark ecmf_benchmark_base --no-multilevel
run_benchmark ecmf_benchmark_p015 \
  --multilevel \
  --ref-probability 0.15 \
  --ref-warmup-steps 800000 \
  --ref-ramp-steps 100 \
  --ref-weight 0.10 \
  --ref-min-gap 0.05 \
  --ref-gate soft \
  --ref-ratio-threshold 2.0 \
  --graph-refresh-steps 1000

echo "$(timestamp) benchmarks complete" >> "$STATUS"
