#!/usr/bin/env bash
ROOT=/18T/ahong/ECMeanFlow
STATUS="$ROOT/gpu2_gpu6_image_cost_ablation_status.log"

echo "=== GPU 2 / GPU 6 ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader | awk -F, '$1 == 2 || $1 == 6'
echo
echo "=== experiment status ==="
tail -n 30 "$STATUS" 2>/dev/null || true
echo
echo "=== latest training records ==="
progress() {
  local log=$1
  local first last first_step step first_time last_time elapsed progressed remain eta
  first=$(grep 'step=' "$log" | head -n 1)
  last=$(grep 'step=' "$log" | tail -n 1)
  [[ -n "$last" ]] || return 0
  step=$(sed -n 's/.*step=\([0-9][0-9]*\).*/\1/p' <<< "$last")
  first_step=$(sed -n 's/.*step=\([0-9][0-9]*\).*/\1/p' <<< "$first")
  first_time=$(date -d "$(cut -c2-20 <<< "$first")" +%s 2>/dev/null || echo 0)
  last_time=$(date -d "$(cut -c2-20 <<< "$last")" +%s 2>/dev/null || echo 0)
  elapsed=$((last_time-first_time))
  progressed=$((step-first_step))
  if (( progressed > 0 && elapsed > 0 && step < 15000 )); then
    remain=$((elapsed*(15000-step)/progressed))
    eta=$(date -u -d "@$remain" '+%Hh %Mm')
    printf 'progress=%d/15000 train_ETA=%s average=%.3f sec/step\n' \
      "$step" "$eta" "$(awk -v e="$elapsed" -v s="$progressed" 'BEGIN {print e/s}')"
  elif (( step >= 15000 )); then
    echo "progress=15000/15000 training finished; evaluation may still be running"
  fi
}

for log in \
  "$ROOT"/work_dir/imagecost_euclidean_15k_s0/log.txt \
  "$ROOT"/work_dir/imagecost_angular_15k_s0/log.txt \
  "$ROOT"/work_dir/imagecost_teacher_fisher_15k_s0/log.txt \
  "$ROOT"/work_dir/imagecost_split_fisher_15k_s0/log.txt; do
  if [[ -f "$log" ]]; then
    echo "--- $log"
    grep 'step=' "$log" | tail -n 1
    progress "$log"
  fi
done
