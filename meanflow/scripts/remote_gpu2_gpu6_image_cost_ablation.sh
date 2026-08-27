#!/usr/bin/env bash
# Matched CIFAR-10 screen of four image coupling costs.
# GPU 2: fixed-geometry controls. GPU 6: EMA-teacher Fisher treatments.
set -uo pipefail

ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
RESULTS="$ROOT/work_dir"
EVAL_ROOT="$ROOT/eval_10k_image_cost_ablation"
STATUS="$ROOT/gpu2_gpu6_image_cost_ablation_status.log"

MAX_STEPS=15000
BATCH_SIZE=128
TRAIN_TIMEOUT=18000
SEED=0

export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
status() { echo "$(timestamp) $*" | tee -a "$STATUS"; }

run_eval() {
  local gpu=$1
  local experiment=$2
  local step=$3
  local checkpoint="$RESULTS/$experiment/checkpoints/$(printf '%07d' "$step").pt"
  local eval_dir="$EVAL_ROOT/$experiment/step${step}"
  if [[ ! -f "$checkpoint" ]]; then
    status "GPU $gpu skip evaluation $experiment step=$step: missing $checkpoint"
    return 1
  fi
  mkdir -p "$eval_dir"
  status "GPU $gpu evaluating $experiment step=$step EMA NFE=1 samples=10240"
  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 1800 "$TORCHRUN" \
    --standalone --nproc_per_node=1 "$ROOT/evaluate.py" \
    --ckpt "$checkpoint" --weights ema --sample-dir "$eval_dir" \
    --per-proc-batch-size 256 --num-fid-samples 10240 --num-steps 1 \
    --global-seed 0 --compute-metrics \
    >> "$RESULTS/$experiment/stdout.log" 2>&1
  local rc=$?
  status "GPU $gpu evaluation $experiment step=$step rc=$rc"
  find "$eval_dir" -type f -name metrics.json -print -exec cat {} \; >> "$STATUS"
  return $rc
}

run_variant() {
  local gpu=$1
  local cost=$2
  local experiment=$3
  shift 3
  local extra=("$@")
  local run_dir="$RESULTS/$experiment"
  mkdir -p "$run_dir"
  status "GPU $gpu starting $experiment cost=$cost seed=$SEED"
  local start
  start=$(date +%s)

  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM "$TRAIN_TIMEOUT" \
    "$PYTHON" "$ROOT/train.py" \
    --exp-name "$experiment" --output-dir "$RESULTS" --data-dir "$DATA" \
    --resolution 32 --batch-size "$BATCH_SIZE" \
    --learning-rate 0.0006 --warmup-steps 500 \
    --max-train-steps "$MAX_STEPS" --checkpointing-steps 5000 \
    --log-every 50 --num-workers 8 --mixed-precision bf16 --allow-tf32 \
    --channels-last --fused-optimizer --seed "$SEED" \
    --path-type linear --weighting adaptive \
    --time-sampler logit_normal --time-mu -2.0 --time-sigma 2.0 \
    --ratio-r-not-equal-t 0.75 --adaptive-p 0.75 \
    --base-objective meanflow --coupling ot --coupling-cost "$cost" \
    --no-ot-normalize-cost --no-multilevel --no-drift-split \
    --ema-decay 0.999 --teacher-ema-decay 0.999 \
    --graph-refresh-steps 0 "${extra[@]}" \
    > "$run_dir/stdout.log" 2>&1
  local train_rc=$?
  local end
  end=$(date +%s)
  status "GPU $gpu training $experiment rc=$train_rc seconds=$((end-start))"
  if [[ $train_rc -ne 0 ]]; then
    tail -n 40 "$run_dir/stdout.log" >> "$STATUS"
    return $train_rc
  fi

  local eval_rc=0
  local step
  for step in 5000 10000 15000; do
    run_eval "$gpu" "$experiment" "$step" || eval_rc=1
  done
  return $eval_rc
}

geometry_worker() {
  local rc=0
  run_variant 2 euclidean imagecost_euclidean_15k_s0 || rc=1
  run_variant 2 angular imagecost_angular_15k_s0 || rc=1
  return $rc
}

fisher_worker() {
  local rc=0
  run_variant 6 teacher_fisher imagecost_teacher_fisher_15k_s0 \
    --fisher-base-cost angular \
    --fisher-warmup-steps 1500 --fisher-ramp-steps 1500 \
    --fisher-probability 1.0 --fisher-feature-temperature 0.5 \
    --fisher-pool-size 8 --fisher-consistency-weight 0.0 || rc=1
  run_variant 6 split_fisher imagecost_split_fisher_15k_s0 \
    --fisher-base-cost angular \
    --fisher-warmup-steps 1500 --fisher-ramp-steps 1500 \
    --fisher-probability 0.25 --fisher-alpha 0.5 \
    --fisher-confidence-temperature 0.01 \
    --fisher-feature-temperature 0.5 --fisher-pool-size 8 \
    --fisher-midpoint 0.5 --fisher-consistency-weight 0.05 || rc=1
  return $rc
}

: > "$STATUS"
mkdir -p "$EVAL_ROOT"
status "launching matched image-cost ablation on GPUs 2 and 6"

geometry_worker &
pid_geometry=$!
fisher_worker &
pid_fisher=$!

wait "$pid_geometry"
rc_geometry=$?
wait "$pid_fisher"
rc_fisher=$?

status "image-cost study finished geometry_rc=$rc_geometry fisher_rc=$rc_fisher"
find "$EVAL_ROOT" -type f -name metrics.json -print -exec cat {} \; >> "$STATUS"
[[ $rc_geometry -eq 0 && $rc_fisher -eq 0 ]]
