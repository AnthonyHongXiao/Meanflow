#!/usr/bin/env bash
set -u

ROOT=/18T/ahong/ECMeanFlow

show_run() {
  local gpu=$1
  local experiment=$2
  local log="$ROOT/work_dir/$experiment/log.txt"
  echo "GPU $gpu $experiment"
  [[ -f "$log" ]] && grep 'step=' "$log" | tail -1
}

while true; do
  clear
  date
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw \
    --format=csv,noheader | sed -n '1p;4p;5p;7p'
  show_run 0 factor2h_mf_s0_50to65k
  show_run 3 factor2h_baw_mf_s0_50to65k
  show_run 4 factor2h_otmf_s0_50to65k
  show_run 6 factor2h_ot_baw_mf_s0_50to65k
  tail -n 16 "$ROOT/gpu0_gpu3_gpu4_gpu6_baw_factorial_2h_status.log" 2>/dev/null
  sleep 30
done
