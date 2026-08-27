#!/usr/bin/env bash
set -euo pipefail

ROOT=/18T/ahong/ECMeanFlow
PYTHON=/18T/ahong/MeanFlow/.venv/bin/python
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

echo "$(timestamp) first experiment waiting for benchmark" >> "$STATUS"
while ! grep -q 'benchmarks complete' "$STATUS" 2>/dev/null; do
  sleep 60
done

seconds=$(awk -F'[ =]' '/ecmf_benchmark_p015 seconds=/{value=$5} END{print value}' "$STATUS")
if [[ ! "$seconds" =~ ^[0-9]+$ ]] || [ "$seconds" -le 0 ]; then
  echo "$(timestamp) invalid benchmark duration: $seconds" >> "$STATUS"
  exit 1
fi

# Target at most 80 minutes of training, rounded to 100 steps. This leaves
# headroom inside the two-hour test budget for checkpointing and two 10k FIDs.
steps=$((4800 * 200 / seconds / 100 * 100))
if [ "$steps" -gt 5000 ]; then steps=5000; fi
if [ "$steps" -lt 1000 ]; then steps=1000; fi
end_step=$((800000 + steps))
experiment="ecmf_p015_${steps}step"
checkpoint_dir="$RESULTS/$experiment/checkpoints"
mkdir -p "$checkpoint_dir" "$EVAL_ROOT"
ln -sfn "$BASE_CKPT" "$checkpoint_dir/0800000.pt"

echo "$(timestamp) first experiment=$experiment steps=$steps end=$end_step" >> "$STATUS"
cd "$ROOT"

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
  --max-train-steps "$end_step" \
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
  --multilevel \
  --ref-probability 0.15 \
  --ref-warmup-steps 800000 \
  --ref-ramp-steps 1000 \
  --ref-weight 0.10 \
  --ref-min-gap 0.05 \
  --ref-gate soft \
  --ref-ratio-threshold 2.0 \
  --graph-refresh-steps 1000
end=$(date +%s)
echo "$(timestamp) first training complete seconds=$((end-start)) checkpoint=$checkpoint_dir/$(printf '%07d' "$end_step").pt" >> "$STATUS"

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
    --compute-metrics
  find "$destination" -type f -name metrics.json -print -exec cat {} \; >> "$STATUS"
}

echo "$(timestamp) evaluating baseline 10k" >> "$STATUS"
evaluate_checkpoint baseline "$BASE_CKPT"
echo "$(timestamp) evaluating proposed 10k" >> "$STATUS"
evaluate_checkpoint proposed "$checkpoint_dir/$(printf '%07d' "$end_step").pt"
echo "$(timestamp) first experiment and evaluations complete" >> "$STATUS"
