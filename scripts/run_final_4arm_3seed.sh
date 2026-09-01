#!/usr/bin/env bash
# Long matched CIFAR-10 comparison: MeanFlow and Bellman versions 1/2/3.
set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
ROOT=${ROOT:-$REPO_ROOT}
CODE=${CODE:-$REPO_ROOT/meanflow}
PYTHON=${PYTHON:-python}
TORCHRUN=${TORCHRUN:-torchrun}
DATA=${DATA:-$ROOT/data/cifar}
START=${START:-}
WORK="$ROOT/work_dir"
EVAL="$ROOT/eval_50k/final_4arm_3seed"
STATUS="$ROOT/final_4arm_3seed_status.log"
SEEDS=(11 12 13)
START_STEP=400000
END_STEP=412000
POST_STEPS=12000
export TMPDIR=${TMPDIR:-/tmp} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
mkdir -p "$WORK" "$EVAL"

if [[ -z "$START" || ! -f "$START" ]]; then
  echo "Set START to the open-source 400k MeanFlow checkpoint." >&2
  exit 2
fi

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
status() { echo "$(stamp) $*" | tee -a "$STATUS"; }

run_method() {
  local gpu=$1 method=$2 version=$3 weight=$4 midpoints=$5 mix=$6 refresh=$7 delayed=$8
  local seed name run_dir eval_dir delayed_flag rc started ended
  for seed in "${SEEDS[@]}"; do
    name="final_${method}_s${seed}"
    run_dir="$WORK/$name"
    eval_dir="$EVAL/$name"
    if [[ -e "$run_dir" || -e "$eval_dir" ]]; then
      status "GPU $gpu refusing overwrite method=$method seed=$seed run=$run_dir eval=$eval_dir"
      return 2
    fi
    mkdir -p "$run_dir/checkpoints" "$eval_dir"
    ln -s "$START" "$run_dir/checkpoints/0400000.pt"
    delayed_flag=--no-bellman1-delayed-teacher
    [[ "$delayed" == true ]] && delayed_flag=--bellman1-delayed-teacher

    started=$(date +%s)
    status "GPU $gpu TRAIN_START method=$method seed=$seed version=$version main_weight=1 relax_weight=$weight midpoints=$midpoints target_mix=$mix graph_refresh_steps=$refresh delayed_teacher=$delayed start_step=$START_STEP end_step=$END_STEP post_steps=$POST_STEPS"
    CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 18000 "$PYTHON" \
      "$CODE/train.py" --exp-name "$name" --output-dir "$WORK" \
      --data-dir "$DATA" --resolution 32 --batch-size 128 \
      --learning-rate 0.00006 --warmup-steps 10000 \
      --resume-step "$START_STEP" --max-train-steps "$END_STEP" \
      --checkpointing-steps 4000 --log-every 100 --num-workers 4 \
      --mixed-precision bf16 --allow-tf32 --channels-last --fused-optimizer \
      --seed "$seed" --path-type linear --weighting adaptive \
      --time-sampler logit_normal --time-mu -2 --time-sigma 2 \
      --ratio-r-not-equal-t 0.75 --adaptive-p 0.75 \
      --main-weight 1 --relax-weight "$weight" --relax-margin 0.0001 \
      --bellman-version "$version" --bellman-midpoints "$midpoints" \
      --bellman-target-mix "$mix" --graph-refresh-steps "$refresh" \
      "$delayed_flag" > "$run_dir/stdout.log" 2>&1
    rc=$?
    ended=$(date +%s)
    echo "$((ended-started))" > "$run_dir/train_seconds.txt"
    status "GPU $gpu TRAIN_DONE method=$method seed=$seed rc=$rc seconds=$((ended-started))"
    [[ $rc -eq 0 ]] || return "$rc"

    status "GPU $gpu EVAL_START method=$method seed=$seed requested_samples=50000 NFE=1 sample_seed=0"
    CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM 3600 "$TORCHRUN" \
      --standalone --nproc_per_node=1 "$CODE/evaluate.py" \
      --ckpt "$run_dir/checkpoints/0412000.pt" --sample-dir "$eval_dir" \
      --per-proc-batch-size 256 --num-fid-samples 50000 --num-steps 1 \
      --global-seed 0 --compute-metrics >> "$run_dir/stdout.log" 2>&1
    rc=$?
    status "GPU $gpu EVAL_DONE method=$method seed=$seed rc=$rc"
    find "$eval_dir" -name metrics.json -print -exec cat {} \; >> "$STATUS"
    [[ $rc -eq 0 ]] || return "$rc"
  done
}

: > "$STATUS"
status "FINAL_START architecture=SongUNet dataset=CIFAR-10 train_size=50000 resolution=32x32x3 seeds=${SEEDS[*]} common_post_steps=$POST_STEPS requested_eval_samples=50000 expected_slowest_wall_hours=9.5"
status "GPU_MAP gpu0=MeanFlow gpu1=Bellman1_original_w0.125 gpu3=Bellman2_w5 gpu4=Bellman3_K2_refresh1000_mix0.25_w7.5"
run_method 0 meanflow bellman1 0 1 0 0 false & pids=("$!")
run_method 1 bellman1 bellman1 0.125 1 0 0 false & pids+=("$!")
run_method 3 bellman2 bellman2 5 1 0 0 false & pids+=("$!")
run_method 4 bellman3 bellman3 7.5 2 0.25 1000 false & pids+=("$!")
printf '%s\n' "${pids[@]}" > "$ROOT/final_4arm_3seed_workers.pids"
status "workers=${pids[*]}"

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
status "FINAL_WORKERS_DONE rc=$rc"
if [[ $rc -eq 0 ]]; then
  ROOT="$ROOT" "$PYTHON" "$SCRIPT_DIR/summarize_final_4arm_3seed.py" \
    >> "$STATUS" 2>&1 || rc=1
fi
status "FINAL_FINISHED rc=$rc summary=$EVAL/paired_summary.json"
exit "$rc"
