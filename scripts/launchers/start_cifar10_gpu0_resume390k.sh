#!/usr/bin/env bash
set -euo pipefail

cd /18T/ahong/MeanFlow-cifar10
log_path="logs/cifar_unet_gpu0_b128_resume390k.log"
pid_path="logs/cifar_unet_gpu0_b128_resume390k.pid"

nohup setsid ./run_cifar10_gpu0_resume390k.sh >"$log_path" 2>&1 </dev/null &
pid=$!
echo "$pid" >"$pid_path"
printf 'PID=%s\nLOG=%s\n' "$pid" "$log_path"
