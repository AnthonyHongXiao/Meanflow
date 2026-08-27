#!/usr/bin/env bash
# Four-way 50k -> 65k continuation from one common undertrained checkpoint.
set -uo pipefail

ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
RESULTS="$ROOT/work_dir"
SOURCE="$RESULTS/mf_control_long160k_s0_20260816/checkpoints/0050000.pt"
EVAL_ROOT="$ROOT/eval_10k_baw_factorial_2h"
STATUS="$ROOT/gpu0_gpu3_gpu4_gpu6_baw_factorial_2h_status.log"
START_STEP=50000
FINAL_STEP=65000

export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
status() { echo "$(timestamp) $*" | tee -a "$STATUS"; }

prepare_run() {
  local experiment=$1
  local run_dir="$RESULTS/$experiment"
  if [[ -e "$run_dir/args.json" ]]; then
    status "refusing to overwrite existing experiment $experiment"
    return 2
  fi
  mkdir -p "$run_dir/checkpoints"
  ln -s "$SOURCE" "$run_dir/checkpoints/0050000.pt"
}

evaluate_final() {
  local gpu=$1
  local experiment=$2
  local checkpoint="$RESULTS/$experiment/checkpoints/0065000.pt"
  local eval_dir="$EVAL_ROOT/$experiment/step_65000"
  mkdir -p "$eval_dir"
  status "GPU $gpu evaluating $experiment EMA NFE=1 samples=10240"
  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 1800 "$TORCHRUN" \
    --standalone --nproc_per_node=1 "$ROOT/evaluate.py" \
    --ckpt "$checkpoint" --weights ema --sample-dir "$eval_dir" \
    --per-proc-batch-size 256 --num-fid-samples 10240 --num-steps 1 \
    --global-seed 0 --compute-metrics \
    >> "$RESULTS/$experiment/stdout.log" 2>&1
  local rc=$?
  status "GPU $gpu evaluation $experiment rc=$rc"
  find "$eval_dir" -type f -name metrics.json -print -exec cat {} \; \
    >> "$STATUS"
  return $rc
}

run_variant() {
  local gpu=$1
  local experiment=$2
  local coupling=$3
  shift 3
  prepare_run "$experiment" || return $?
  local run_dir="$RESULTS/$experiment"
  status "GPU $gpu starting $experiment coupling=$coupling steps=$START_STEP->$FINAL_STEP"
  local start_time
  start_time=$(date +%s)

  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 12000 "$PYTHON" \
    "$ROOT/train.py" --exp-name "$experiment" --output-dir "$RESULTS" \
    --data-dir "$DATA" --resolution 32 --batch-size 128 \
    --learning-rate 0.0006 --warmup-steps 1000 \
    --resume-step "$START_STEP" --max-train-steps "$FINAL_STEP" \
    --checkpointing-steps 100000 --log-every 50 --num-workers 8 \
    --mixed-precision bf16 --allow-tf32 --channels-last --fused-optimizer \
    --seed 0 --path-type linear --weighting adaptive \
    --time-sampler logit_normal --time-mu -2.0 --time-sigma 2.0 \
    --ratio-r-not-equal-t 0.75 --adaptive-p 0.75 \
    --base-objective meanflow --coupling "$coupling" \
    --coupling-cost euclidean --no-ot-normalize-cost --no-multilevel \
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
  evaluate_final "$gpu" "$experiment"
}

bellman_args=(
  --drift-split --drift-objective reweight --drift-probability 0.125
  --drift-warmup-steps 50000 --drift-ramp-steps 1000 --drift-weight 1.0
  --drift-min-gap 0.05 --drift-gate hard --drift-trust-margin 0.0
  --drift-midpoint-min 0.2 --drift-midpoint-max 0.8
  --drift-candidates 4 --drift-selection hard --drift-path-gate
)

mkdir -p "$EVAL_ROOT"
if [[ ! -f "$SOURCE" ]]; then
  echo "missing common checkpoint $SOURCE" >&2
  exit 2
fi
: > "$STATUS"
status "launching four-way Bellman advantage-weighting factorial"

run_variant 0 factor2h_mf_s0_50to65k independent --no-drift-split &
PID0=$!
run_variant 3 factor2h_baw_mf_s0_50to65k independent "${bellman_args[@]}" &
PID3=$!
run_variant 4 factor2h_otmf_s0_50to65k ot --no-drift-split &
PID4=$!
run_variant 6 factor2h_ot_baw_mf_s0_50to65k ot "${bellman_args[@]}" &
PID6=$!
printf '%s\n' "$PID0" > "$ROOT/gpu0_baw_factorial.pid"
printf '%s\n' "$PID3" > "$ROOT/gpu3_baw_factorial.pid"
printf '%s\n' "$PID4" > "$ROOT/gpu4_baw_factorial.pid"
printf '%s\n' "$PID6" > "$ROOT/gpu6_baw_factorial.pid"
status "workers pids gpu0=$PID0 gpu3=$PID3 gpu4=$PID4 gpu6=$PID6"

RC0=0
RC3=0
RC4=0
RC6=0
wait "$PID0" || RC0=$?
wait "$PID3" || RC3=$?
wait "$PID4" || RC4=$?
wait "$PID6" || RC6=$?
status "all workers finished rc0=$RC0 rc3=$RC3 rc4=$RC4 rc6=$RC6"
exit $((RC0 != 0 || RC3 != 0 || RC4 != 0 || RC6 != 0))
