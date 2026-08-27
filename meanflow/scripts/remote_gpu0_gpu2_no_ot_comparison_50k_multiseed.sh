#!/usr/bin/env bash
# Matched larger-scale replication of the original no-OT comparison experiment.
# This file is intentionally only a launcher; creating it does not start training.
set -uo pipefail

ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
RESULTS="$ROOT/work_dir"

# Override from the shell if a smaller pilot is desired.
MAX_STEPS=${MAX_STEPS:-50000}
BATCH_SIZE=${BATCH_SIZE:-128}
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-30000}
SEEDS_TEXT=${SEEDS:-"0 1 2 3 4"}
EVAL_STEPS_TEXT=${EVAL_STEPS:-"10000 30000 50000"}
read -r -a SEED_LIST <<< "$SEEDS_TEXT"
read -r -a EVAL_STEP_LIST <<< "$EVAL_STEPS_TEXT"

TAG="noot_v1_${MAX_STEPS}step_b${BATCH_SIZE}"
EVAL_ROOT="$ROOT/eval_10k_${TAG}"
STATUS="$ROOT/gpu0_gpu2_${TAG}_status.log"
SUMMARY="$EVAL_ROOT/paired_summary.json"

export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
status() { echo "$(timestamp) $*" | tee -a "$STATUS"; }
checkpoint_name() { printf '%07d.pt' "$1"; }

evaluate_checkpoint() {
  local gpu=$1
  local experiment=$2
  local step=$3
  local run_dir="$RESULTS/$experiment"
  local checkpoint="$run_dir/checkpoints/$(checkpoint_name "$step")"
  local eval_dir="$EVAL_ROOT/$experiment/step_${step}"

  if [[ ! -f "$checkpoint" ]]; then
    status "GPU $gpu skipping missing checkpoint $checkpoint"
    return 0
  fi

  mkdir -p "$eval_dir"
  status "GPU $gpu evaluating $experiment step=$step EMA at 1 NFE"
  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 1200 "$TORCHRUN" \
    --standalone --nproc_per_node=1 "$ROOT/evaluate.py" \
    --ckpt "$checkpoint" --weights ema --sample-dir "$eval_dir" \
    --per-proc-batch-size 256 --num-fid-samples 10240 --num-steps 1 \
    --global-seed 0 --compute-metrics >> "$run_dir/stdout.log" 2>&1
  local eval_rc=$?
  status "GPU $gpu evaluation $experiment step=$step rc=$eval_rc"
  find "$eval_dir" -type f -name metrics.json -print -exec cat {} \; >> "$STATUS"
  return $eval_rc
}

run_experiment() {
  local gpu=$1
  local experiment=$2
  local seed=$3
  shift 3

  local run_dir="$RESULTS/$experiment"
  local final_checkpoint="$run_dir/checkpoints/$(checkpoint_name "$MAX_STEPS")"
  mkdir -p "$run_dir" "$EVAL_ROOT/$experiment"

  status "GPU $gpu starting $experiment seed=$seed from scratch"
  local start
  start=$(date +%s)

  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM "$TRAIN_TIMEOUT" \
    "$PYTHON" "$ROOT/train.py" \
    --exp-name "$experiment" --output-dir "$RESULTS" --data-dir "$DATA" \
    --resolution 32 --batch-size "$BATCH_SIZE" \
    --learning-rate 0.0006 --warmup-steps 500 \
    --max-train-steps "$MAX_STEPS" --checkpointing-steps 10000 \
    --log-every 50 --num-workers 8 --mixed-precision bf16 --allow-tf32 \
    --channels-last --fused-optimizer --seed "$seed" \
    --path-type linear --weighting adaptive \
    --time-sampler logit_normal --time-mu -2.0 --time-sigma 2.0 \
    --ratio-r-not-equal-t 0.75 --adaptive-p 0.75 \
    --base-objective meanflow --coupling independent --no-multilevel \
    --ema-decay 0.999 --teacher-ema-decay 0.999 \
    --graph-refresh-steps 0 "$@" > "$run_dir/stdout.log" 2>&1
  local train_rc=$?
  local train_end
  train_end=$(date +%s)
  status "GPU $gpu training $experiment rc=$train_rc seconds=$((train_end-start))"

  if [[ $train_rc -ne 0 || ! -f "$final_checkpoint" ]]; then
    status "GPU $gpu $experiment stopped before complete evaluation"
    return $train_rc
  fi

  local step
  for step in "${EVAL_STEP_LIST[@]}"; do
    evaluate_checkpoint "$gpu" "$experiment" "$step" || return $?
  done
}

run_seed_pair() {
  local seed=$1
  local control="mf_control_${TAG}_s${seed}"
  local treatment="mfsplit_compare_${TAG}_s${seed}"

  # Matched no-OT MeanFlow control on GPU 0.
  run_experiment 0 "$control" "$seed" --no-drift-split &
  local pid_control=$!

  # Original v1 comparison on GPU 2.  --no-drift-path-gate is explicit:
  # split EMA teacher is compared with the online direct student against z_r.
  run_experiment 2 "$treatment" "$seed" \
    --drift-split --drift-probability 0.25 \
    --drift-warmup-steps 1000 --drift-ramp-steps 1000 \
    --drift-weight 0.10 --drift-min-gap 0.05 --drift-gate hard \
    --drift-trust-margin 0.0 --drift-midpoint-min 0.25 \
    --drift-midpoint-max 0.75 --drift-rank-weight 1.0 \
    --drift-align-weight 1.0 --no-drift-path-gate &
  local pid_treatment=$!

  wait "$pid_control"
  local rc_control=$?
  wait "$pid_treatment"
  local rc_treatment=$?
  status "seed=$seed finished control_rc=$rc_control treatment_rc=$rc_treatment"
  [[ $rc_control -eq 0 && $rc_treatment -eq 0 ]]
}

: > "$STATUS"
mkdir -p "$EVAL_ROOT"
status "configured matched no-OT comparison tag=$TAG seeds=${SEED_LIST[*]}"

overall_rc=0
for seed in "${SEED_LIST[@]}"; do
  if ! run_seed_pair "$seed"; then
    overall_rc=1
    status "seed=$seed failed; continuing to preserve completed replications"
  fi
done

"$PYTHON" "$ROOT/scripts/summarize_no_ot_comparison.py" \
  --eval-root "$EVAL_ROOT" --tag "$TAG" \
  --seeds "${SEED_LIST[@]}" --output "$SUMMARY" | tee -a "$STATUS"
status "all requested seeds finished overall_rc=$overall_rc summary=$SUMMARY"
exit "$overall_rc"
