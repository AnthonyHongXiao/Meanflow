#!/usr/bin/env bash
# GPU 0: OT + MeanFlow + original v1 teacher/student comparison.
# GPU 2: independent coupling + the identical MeanFlow/comparison objective.
set -uo pipefail

ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
TORCHRUN=/18T/ahong/MeanFlow/.venv/bin/torchrun
DATA=/18T/ahong/MeanFlow-cifar10/data/cifar
RESULTS="$ROOT/work_dir"

MAX_STEPS=15000
BATCH_SIZE=128
TRAIN_TIMEOUT=8400
SEEDS=(0 1 2 3 4)
TAG="v1compare_15k_ema999"
EVAL_ROOT="$ROOT/eval_10k_ot_vs_noot_${TAG}"
STATUS="$ROOT/gpu0_gpu2_ot_vs_noot_${TAG}_status.log"
SUMMARY="$EVAL_ROOT/paired_summary.json"

export TMPDIR=/18T/ahong/tmp
export OMP_NUM_THREADS=1

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
status() { echo "$(timestamp) $*" | tee -a "$STATUS"; }

run_one() {
  local gpu=$1
  local coupling=$2
  local experiment=$3
  local seed=$4
  local run_dir="$RESULTS/$experiment"
  local checkpoint="$run_dir/checkpoints/0015000.pt"
  local eval_dir="$EVAL_ROOT/$experiment"

  mkdir -p "$run_dir" "$eval_dir"
  status "GPU $gpu starting $experiment coupling=$coupling seed=$seed"
  local start
  start=$(date +%s)

  local coupling_args=(--coupling independent)
  if [[ "$coupling" == "ot" ]]; then
    coupling_args=(--coupling ot --no-ot-normalize-cost)
  fi

  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM "$TRAIN_TIMEOUT" \
    "$PYTHON" "$ROOT/train.py" \
    --exp-name "$experiment" --output-dir "$RESULTS" --data-dir "$DATA" \
    --resolution 32 --batch-size "$BATCH_SIZE" \
    --learning-rate 0.0006 --warmup-steps 500 \
    --max-train-steps "$MAX_STEPS" --checkpointing-steps 5000 \
    --log-every 50 --num-workers 8 --mixed-precision bf16 --allow-tf32 \
    --channels-last --fused-optimizer --seed "$seed" \
    --path-type linear --weighting adaptive \
    --time-sampler logit_normal --time-mu -2.0 --time-sigma 2.0 \
    --ratio-r-not-equal-t 0.75 --adaptive-p 0.75 \
    --base-objective meanflow "${coupling_args[@]}" --no-multilevel \
    --ema-decay 0.999 --teacher-ema-decay 0.999 \
    --graph-refresh-steps 0 \
    --drift-split --drift-probability 0.25 \
    --drift-warmup-steps 1000 --drift-ramp-steps 1000 \
    --drift-weight 0.10 --drift-min-gap 0.05 --drift-gate hard \
    --drift-trust-margin 0.0 --drift-midpoint-min 0.25 \
    --drift-midpoint-max 0.75 --drift-rank-weight 1.0 \
    --drift-align-weight 1.0 --no-drift-path-gate \
    > "$run_dir/stdout.log" 2>&1
  local train_rc=$?
  local train_end
  train_end=$(date +%s)
  status "GPU $gpu training $experiment rc=$train_rc seconds=$((train_end-start))"

  if [[ $train_rc -ne 0 || ! -f "$checkpoint" ]]; then
    status "GPU $gpu $experiment missing final checkpoint=$checkpoint"
    return $train_rc
  fi

  status "GPU $gpu evaluating $experiment EMA at 1 NFE with 10240 samples"
  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 1200 "$TORCHRUN" \
    --standalone --nproc_per_node=1 "$ROOT/evaluate.py" \
    --ckpt "$checkpoint" --weights ema --sample-dir "$eval_dir" \
    --per-proc-batch-size 256 --num-fid-samples 10240 --num-steps 1 \
    --global-seed 0 --compute-metrics >> "$run_dir/stdout.log" 2>&1
  local eval_rc=$?
  local end
  end=$(date +%s)
  status "GPU $gpu evaluation $experiment rc=$eval_rc total_seconds=$((end-start))"
  find "$eval_dir" -type f -name metrics.json -print -exec cat {} \; >> "$STATUS"
  return $eval_rc
}

run_worker() {
  local gpu=$1
  local coupling=$2
  local prefix=$3
  local worker_rc=0
  local seed
  for seed in "${SEEDS[@]}"; do
    if ! run_one "$gpu" "$coupling" "${prefix}_${TAG}_s${seed}" "$seed"; then
      worker_rc=1
      status "GPU $gpu coupling=$coupling seed=$seed failed; continuing"
    fi
  done
  return $worker_rc
}

: > "$STATUS"
mkdir -p "$EVAL_ROOT"
status "launching fixed-hyperparameter OT-vs-no-OT v1 comparison seeds=${SEEDS[*]}"

run_worker 0 ot otsplit &
pid_ot=$!
run_worker 2 independent indsplit &
pid_noot=$!

wait "$pid_ot"
rc_ot=$?
wait "$pid_noot"
rc_noot=$?

"$PYTHON" "$ROOT/scripts/summarize_ot_vs_noot_v1.py" \
  --eval-root "$EVAL_ROOT" --tag "$TAG" --seeds "${SEEDS[@]}" \
  --output "$SUMMARY" | tee -a "$STATUS"
status "study finished ot_rc=$rc_ot noot_rc=$rc_noot summary=$SUMMARY"
[[ $rc_ot -eq 0 && $rc_noot -eq 0 ]]
