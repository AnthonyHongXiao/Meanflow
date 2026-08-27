#!/usr/bin/env bash
set -uo pipefail

ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
RESULTS="$ROOT/work_dir"
EVAL_ROOT="$ROOT/eval_10k_ot_drift_crossover"
STATUS="$ROOT/gpu0_gpu2_ot_drift_crossover_status.log"

export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
status() { echo "$(timestamp) $*" | tee -a "$STATUS"; }

run_treatment() {
  local gpu=$1
  local experiment=$2
  local seed=$3
  shift 3

  local run_dir="$RESULTS/$experiment"
  local checkpoint="$run_dir/checkpoints/0008000.pt"
  local eval_dir="$EVAL_ROOT/$experiment"
  mkdir -p "$run_dir" "$eval_dir"

  status "GPU $gpu starting $experiment seed=$seed from scratch"
  local start
  start=$(date +%s)

  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 6000 "$PYTHON" "$ROOT/train.py" \
    --exp-name "$experiment" --output-dir "$RESULTS" --data-dir "$DATA" \
    --resolution 32 --batch-size 128 --learning-rate 0.0006 --warmup-steps 500 \
    --max-train-steps 8000 --checkpointing-steps 1000 --log-every 50 \
    --num-workers 8 --mixed-precision bf16 --allow-tf32 --channels-last \
    --fused-optimizer --seed "$seed" --path-type linear --weighting adaptive \
    --time-sampler logit_normal --time-mu -2.0 --time-sigma 2.0 \
    --ratio-r-not-equal-t 0.75 --adaptive-p 0.75 --base-objective meanflow \
    --coupling ot --no-ot-normalize-cost --no-multilevel \
    --ema-decay 0.999 --teacher-ema-decay 0.999 --graph-refresh-steps 0 \
    --drift-split --drift-min-gap 0.05 --drift-gate hard \
    --drift-trust-margin 0.0 --drift-midpoint-min 0.25 \
    --drift-midpoint-max 0.75 --drift-rank-weight 1.0 \
    --drift-align-weight 1.0 "$@" > "$run_dir/stdout.log" 2>&1
  local train_rc=$?
  local train_end
  train_end=$(date +%s)
  status "GPU $gpu training $experiment rc=$train_rc seconds=$((train_end-start))"

  if [[ $train_rc -ne 0 || ! -f "$checkpoint" ]]; then
    status "GPU $gpu $experiment stopped before evaluation; checkpoint=$checkpoint"
    return $train_rc
  fi

  status "GPU $gpu evaluating EMA $experiment at 1 NFE with 10240 samples"
  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 900 "$TORCHRUN" \
    --standalone --nproc_per_node=1 "$ROOT/evaluate.py" \
    --ckpt "$checkpoint" --weights ema --sample-dir "$eval_dir" \
    --per-proc-batch-size 256 --num-fid-samples 10240 --num-steps 1 \
    --compute-metrics >> "$run_dir/stdout.log" 2>&1
  local eval_rc=$?
  local end
  end=$(date +%s)
  status "GPU $gpu evaluation $experiment rc=$eval_rc total_seconds=$((end-start))"
  find "$eval_dir" -type f -name metrics.json -print -exec cat {} \; >> "$STATUS"
  return $eval_rc
}

: > "$STATUS"
status "launching schedule-by-seed crossover treatments"

run_treatment 0 otsplit_drift_v1_p025_w010_warm1k_8k_ema999_s1 1 \
  --drift-probability 0.25 --drift-warmup-steps 1000 \
  --drift-ramp-steps 1000 --drift-weight 0.10 &
pid_v1_s1=$!

run_treatment 2 otsplit_drift_v2_p0125_w020_warm3k_8k_ema999_s0 0 \
  --drift-probability 0.125 --drift-warmup-steps 3000 \
  --drift-ramp-steps 500 --drift-weight 0.20 &
pid_v2_s0=$!

wait "$pid_v1_s1"
rc_v1_s1=$?
wait "$pid_v2_s0"
rc_v2_s0=$?

status "all crossover runs finished v1_s1_rc=$rc_v1_s1 v2_s0_rc=$rc_v2_s0"
