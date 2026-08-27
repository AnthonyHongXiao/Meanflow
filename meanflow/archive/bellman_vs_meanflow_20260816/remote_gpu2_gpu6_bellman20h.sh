#!/usr/bin/env bash
# Long wall-clock comparison of plain MeanFlow and Bellman path MeanFlow.
set -uo pipefail

ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
RESULTS="$ROOT/work_dir"
EVAL_ROOT="$ROOT/eval_10k_bellman20h"
STATUS="$ROOT/gpu2_gpu6_bellman20h_status.log"
CONTROL=mf_control_long160k_s0_20260816
TREATMENT=bellman_mf4_long100k_s0_20260816
CONTROL_STEPS=160000
TREATMENT_STEPS=100000

export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
status() { echo "$(timestamp) $*" | tee -a "$STATUS"; }
checkpoint_name() { printf '%07d.pt' "$1"; }

evaluate_checkpoint() {
  local gpu=$1
  local experiment=$2
  local step=$3
  local checkpoint="$RESULTS/$experiment/checkpoints/$(checkpoint_name "$step")"
  local eval_dir="$EVAL_ROOT/$experiment/step_${step}"
  if [[ ! -f "$checkpoint" ]]; then
    status "GPU $gpu missing evaluation checkpoint $checkpoint"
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
  find "$eval_dir" -type f -name metrics.json -print -exec cat {} \; \
    >> "$STATUS"
  return $rc
}

train_variant() {
  local gpu=$1
  local experiment=$2
  local max_steps=$3
  shift 3
  local run_dir="$RESULTS/$experiment"
  if [[ -e "$run_dir/args.json" ]]; then
    status "GPU $gpu refusing to overwrite existing experiment $experiment"
    return 2
  fi
  mkdir -p "$run_dir"
  status "GPU $gpu starting $experiment max_steps=$max_steps seed=0"
  local start_time
  start_time=$(date +%s)

  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 90000 "$PYTHON" \
    "$ROOT/train.py" \
    --exp-name "$experiment" --output-dir "$RESULTS" --data-dir "$DATA" \
    --resolution 32 --batch-size 128 --learning-rate 0.0006 \
    --warmup-steps 1000 --max-train-steps "$max_steps" \
    --checkpointing-steps 25000 --log-every 50 --num-workers 8 \
    --mixed-precision bf16 --allow-tf32 --channels-last --fused-optimizer \
    --seed 0 --path-type linear --weighting adaptive \
    --time-sampler logit_normal --time-mu -2.0 --time-sigma 2.0 \
    --ratio-r-not-equal-t 0.75 --adaptive-p 0.75 \
    --base-objective meanflow --coupling independent --no-multilevel \
    --ema-decay 0.99995 --teacher-ema-decay 0.999 \
    --graph-refresh-steps 0 "$@" > "$run_dir/stdout.log" 2>&1
  local train_rc=$?
  local end_time
  end_time=$(date +%s)
  status "GPU $gpu training $experiment rc=$train_rc seconds=$((end_time-start_time))"
  if [[ $train_rc -ne 0 ]]; then
    tail -n 40 "$run_dir/stdout.log" | tr -cd '\11\12\15\40-\176' \
      >> "$STATUS"
    return $train_rc
  fi
}

control_worker() {
  local rc=0
  train_variant 2 "$CONTROL" "$CONTROL_STEPS" --no-drift-split || rc=1
  if [[ $rc -eq 0 ]]; then
    local step
    for step in 25000 50000 75000 100000 125000 150000 160000; do
      evaluate_checkpoint 2 "$CONTROL" "$step" || rc=1
    done
  fi
  status "GPU 2 control worker complete rc=$rc"
  return $rc
}

treatment_worker() {
  local rc=0
  train_variant 6 "$TREATMENT" "$TREATMENT_STEPS" \
    --drift-split --drift-probability 0.125 \
    --drift-warmup-steps 2000 --drift-ramp-steps 4000 \
    --drift-weight 0.5 --drift-min-gap 0.05 --drift-gate hard \
    --drift-trust-margin 0.0 --drift-midpoint-min 0.2 \
    --drift-midpoint-max 0.8 --drift-candidates 4 \
    --drift-selection hard --drift-rank-weight 0.25 \
    --drift-align-weight 1.0 --drift-path-gate || rc=1
  if [[ $rc -eq 0 ]]; then
    local step
    for step in 25000 50000 75000 100000; do
      evaluate_checkpoint 6 "$TREATMENT" "$step" || rc=1
    done
  fi
  status "GPU 6 treatment worker complete rc=$rc"
  return $rc
}

mkdir -p "$EVAL_ROOT"
: > "$STATUS"
status "launching matched wall-clock study"
control_worker &
CONTROL_PID=$!
treatment_worker &
TREATMENT_PID=$!
printf '%s\n' "$CONTROL_PID" > "$ROOT/gpu2_bellman20h.pid"
printf '%s\n' "$TREATMENT_PID" > "$ROOT/gpu6_bellman20h.pid"
status "workers control_pid=$CONTROL_PID treatment_pid=$TREATMENT_PID"

CONTROL_RC=0
TREATMENT_RC=0
wait "$CONTROL_PID" || CONTROL_RC=$?
wait "$TREATMENT_PID" || TREATMENT_RC=$?
status "all workers finished control_rc=$CONTROL_RC treatment_rc=$TREATMENT_RC"
exit $((CONTROL_RC != 0 || TREATMENT_RC != 0))
