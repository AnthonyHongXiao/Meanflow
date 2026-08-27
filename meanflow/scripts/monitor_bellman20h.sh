#!/usr/bin/env bash
set -u

ROOT=/18T/ahong/ECMeanFlow
CONTROL=mf_control_long160k_s0_20260816
TREATMENT=bellman_mf4_long100k_s0_20260816

show_run() {
  local gpu=$1
  local experiment=$2
  local target=$3
  local pid_file=$4
  local log="$ROOT/work_dir/$experiment/log.txt"
  local pid=""
  local elapsed=0
  local step=0
  local eta="unknown"
  [[ -f "$pid_file" ]] && pid=$(cat "$pid_file")
  if [[ -n "$pid" ]] && ps -p "$pid" >/dev/null 2>&1; then
    elapsed=$(ps -p "$pid" -o etimes= | tr -d ' ')
  fi
  if [[ -f "$log" ]]; then
    step=$(grep -o 'step=[0-9]*' "$log" | tail -1 | cut -d= -f2)
    step=${step:-0}
    if [[ $step -gt 0 && $elapsed -gt 0 ]]; then
      eta=$((elapsed * (target - step) / step))
      [[ $eta -lt 0 ]] && eta=0
      eta=$(printf '%02dh:%02dm' $((eta / 3600)) $(((eta % 3600) / 60)))
    fi
  fi
  echo "GPU $gpu $experiment step=$step/$target elapsed=$((elapsed/3600))h$(((elapsed%3600)/60))m ETA=$eta"
  [[ -f "$log" ]] && grep 'step=' "$log" | tail -1
}

while true; do
  clear
  date
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw \
    --format=csv,noheader | sed -n '3p;7p'
  show_run 2 "$CONTROL" 160000 "$ROOT/gpu2_bellman20h.pid"
  show_run 6 "$TREATMENT" 100000 "$ROOT/gpu6_bellman20h.pid"
  tail -n 12 "$ROOT/gpu2_gpu6_bellman20h_status.log" 2>/dev/null
  sleep 30
done
