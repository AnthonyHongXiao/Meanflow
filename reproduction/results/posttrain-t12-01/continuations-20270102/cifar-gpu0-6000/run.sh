#!/usr/bin/env bash
set -euo pipefail
umask 077
export HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../cifar-gpu3"
export Q="$PWD" D="$(dirname "$PWD")"
export U="$R/cotj_tables_20261201_v1/upstream/imm_release"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
if [[ "$2" == verify* ]];then export CUDA_VISIBLE_DEVICES=""
else
 test "$CUDA_VISIBLE_DEVICES" = "$(sed -n '1p' "$D/gpu.ids")"
 test "$CUDA_VISIBLE_DEVICES" = "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
fi
case "$1" in
 imm) export PYTHONPATH="$D/extra:$U/code:$R/../source:$R/cotj_tables_20261201_v1/imm_deps";;
 ctm) export PYTHONPATH="$D/extra-ctm:$D/extra:$Q/ctm-cifar10-main:$R/../source";;
 *) exit 2;;
esac
exec "$P" -B -u "$HERE/worker.py" "$@"
