#!/usr/bin/env bash
set -euo pipefail

ROOT=/18T/ahong/ECMeanFlow
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
EVAL_ROOT="$ROOT/eval_50k"
STATUS="$ROOT/gpu0_eval_50k_status.log"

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
  echo "$(timestamp) evaluating $label" >> "$STATUS"
  timeout --signal=TERM 1800 "$TORCHRUN" --standalone --nproc_per_node=1 \
    "$ROOT/evaluate.py" \
    --ckpt "$checkpoint" \
    --sample-dir "$destination" \
    --per-proc-batch-size 256 \
    --num-fid-samples 50000 \
    --num-steps 1 \
    --reuse-existing-samples \
    --compute-metrics
  find "$destination" -type f -name metrics.json -print -exec cat {} \; >> "$STATUS"
}

: > "$STATUS"
evaluate_checkpoint original800k \
  /18T/ahong/MeanFlow-cifar10/work_dir/cifar_unet_single_h100_b128/checkpoints/0800000.pt
evaluate_checkpoint control805k \
  "$ROOT/work_dir/mf_control_5000step/checkpoints/0805000.pt"
evaluate_checkpoint soft805k \
  "$ROOT/work_dir/ecmf_p015_5000step/checkpoints/0805000.pt"
evaluate_checkpoint hard805k \
  "$ROOT/work_dir/ecmf_hard_p015_5000step/checkpoints/0805000.pt"
echo "$(timestamp) all 50k evaluations complete" >> "$STATUS"
