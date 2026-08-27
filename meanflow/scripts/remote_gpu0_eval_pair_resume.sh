#!/usr/bin/env bash
set -euo pipefail

ROOT=/18T/ahong/ECMeanFlow
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
BASE_CKPT=/18T/ahong/MeanFlow-cifar10/work_dir/cifar_unet_single_h100_b128/checkpoints/0800000.pt
PROPOSED_CKPT="$ROOT/work_dir/ecmf_p015_5000step/checkpoints/0805000.pt"
EVAL_ROOT="$ROOT/eval_10k"
STATUS="$ROOT/gpu0_loop_status.log"

export CUDA_VISIBLE_DEVICES=0
export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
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

echo "$(timestamp) resuming paired evaluation from verified local CIFAR-10 cache" >> "$STATUS"
evaluate_checkpoint baseline "$BASE_CKPT"
echo "$(timestamp) evaluating proposed 10k" >> "$STATUS"
evaluate_checkpoint proposed "$PROPOSED_CKPT"
echo "$(timestamp) first experiment and evaluations complete" >> "$STATUS"
