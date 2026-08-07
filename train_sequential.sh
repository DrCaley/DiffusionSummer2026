#!/bin/bash
# Sequential training: waits for autoencoder to finish, then trains physics, then AtmoDist.
# Usage: bash train_sequential.sh <ae_pid>
# All logs go to /root/autoencoder_train/*.log

set -e
PICKLE="/root/ocean_ddpm/data.pickle"
TRAIN_DIR="/root/autoencoder_train"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ── 1. Auto-find autoencoder PID and wait for it to finish ────────────────────
AE_PID=$(pgrep -f "train_autoencoder.py" | head -1 || true)
if [ -n "$AE_PID" ]; then
    log "Waiting for autoencoder training (PID $AE_PID) to finish..."
    while kill -0 "$AE_PID" 2>/dev/null; do
        sleep 60
    done
    log "Autoencoder training finished (PID $AE_PID exited)."
else
    log "No autoencoder process found; assuming it already finished."
fi

# ── 2. Train physics-informed model ───────────────────────────────────────────
log "Starting physics-informed training..."
cd "$TRAIN_DIR"
python3 -u train_physics_informed.py \
    --pickle "$PICKLE" \
    --schedule linear \
    --epochs 2000 \
    --batch 32 \
    --patience 50 \
    --save_dir "$TRAIN_DIR/checkpoints_physics" \
    > "$TRAIN_DIR/train_physics.log" 2>&1
log "Physics training complete."

# ── 3. Train AtmoDist model ────────────────────────────────────────────────────
log "Starting AtmoDist training..."
python3 -u train_atmodist.py \
    --pickle "$PICKLE" \
    --epochs 1000 \
    --batch 64 \
    --patience 50 \
    --save_dir "$TRAIN_DIR/checkpoints_atmodist" \
    > "$TRAIN_DIR/train_atmodist.log" 2>&1
log "AtmoDist training complete."

log "All training jobs finished."
