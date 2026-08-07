#!/bin/bash
# Sequential training: blue_noise (in Colored Noise Test), then eddy_aware (in Eddy Aware Noise).
# Each runs with patience=50, up to 500 epochs.
set -e
export PYTHONUNBUFFERED=1

PYTHON=/root/ocean_ddpm/venv/bin/python
PICKLE=/root/model_pink_noise/data.pickle
ROOT=/root/DiffusionSummer2026

echo "============================================"
echo "Phase 1: Training blue_noise model"
echo "Started: $(date)"
echo "============================================"

$PYTHON "$ROOT/Colored Noise Test/blue_noise/train.py" \
    --pickle  $PICKLE \
    --epochs  500 \
    --patience 50 \
    --save_every 50

echo ""
echo "============================================"
echo "Phase 2: Training eddy_aware_noise model"
echo "Started: $(date)"
echo "============================================"

$PYTHON "$ROOT/Eddy Aware Noise/train.py" \
    --pickle  $PICKLE \
    --epochs  500 \
    --patience 50 \
    --save_every 50

echo ""
echo "============================================"
echo "ALL TRAINING COMPLETE: $(date)"
echo "============================================"
