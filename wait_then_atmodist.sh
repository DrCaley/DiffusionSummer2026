#!/bin/bash
# Waits for physics training to finish, then launches AtmoDist.
PHYS_PID=$(pgrep -f train_physics_informed | head -1)
echo "[$(date)] Watcher started. Physics PID: $PHYS_PID"

if [ -n "$PHYS_PID" ]; then
    while kill -0 "$PHYS_PID" 2>/dev/null; do
        sleep 60
    done
    echo "[$(date)] Physics done. Starting AtmoDist..."
else
    echo "[$(date)] Physics not running. Starting AtmoDist immediately..."
fi

cd /root/autoencoder_train
python3 -u train_atmodist.py \
    --pickle /root/ocean_ddpm/data.pickle \
    --epochs 1000 \
    --batch 64 \
    --patience 50 \
    --save_dir /root/autoencoder_train/checkpoints_atmodist \
    > /root/autoencoder_train/train_atmodist.log 2>&1

echo "[$(date)] AtmoDist done."
