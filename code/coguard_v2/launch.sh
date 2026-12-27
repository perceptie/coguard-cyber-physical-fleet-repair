#!/bin/sh
# Launch from the synchronized package on a Linux host.
set -eu
cd "$(dirname "$0")/.."
: "${COGUARD_PYTHON:?select the project PyTorch interpreter}"
: "${COGUARD_OUTPUT:?select the authorized output directory}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  train)
    uptime
    nvidia-smi -i 0 --query-gpu=index,name,pci.bus_id,memory.used,utilization.gpu --format=csv
    exec nice -n 5 "$COGUARD_PYTHON" -B -u -m coguard_v2.train_coguard_v2 --output "$COGUARD_OUTPUT" --workers 8 ;;
  validate)
    exec nice -n 5 "$COGUARD_PYTHON" -B -u -m coguard_v2.validate --output "$COGUARD_OUTPUT" ;;
  *)
    echo "Usage: sh coguard_v2/launch.sh train|validate" >&2
    exit 2 ;;
esac
