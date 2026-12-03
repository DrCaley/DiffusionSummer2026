#!/bin/bash
# Experiment 01, full run. From the repo root on the GPU box:
#   PY=/venv/main/bin/python DDPM_SRC=/workspace/DDPMLibrary/src WORKERS=6 bash experiments/exp01_ramhead_fold/run.sh
# Safe to rerun: a finished build or V-CNN is reused, the residual model resumes.
set -euo pipefail
PY=${PY:-python}
DDPM_SRC=${DDPM_SRC:-../DDPMLibrary/src}
WORKERS=${WORKERS:-6}          # data-loading workers; keep below the box's CPU count
DATA=Datasets/full_island
OUT=Models/exp01
LOG=results/exp01
mkdir -p "$OUT" "$LOG"
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "1/5 build dataset"
if [ ! -f "$DATA/meta.json" ]; then
  $PY data/build_full_island_dataset.py --out_dir "$DATA" --verify 2>&1 | tee "$LOG/build.log"
elif [ ! -f "$DATA/fold_cases.json" ]; then     # builds made before experiment 02
  $PY data/build_full_island_dataset.py --out_dir "$DATA" --fold_cases_only 2>&1 | tee "$LOG/fold_cases.log"
else
  echo "  exists: $DATA/meta.json"
fi

stamp "2/5 check dataset rules"
$PY tests/test_window_dataset.py --data "$DATA" --fold ramhead --n 2000 2>&1 | tee "$LOG/test_window_dataset.log"

stamp "3/5 train V-CNN"
if ! grep -q "^done\.$" "$OUT/vcnn/train_vcnn.log" 2>/dev/null; then
  $PY baselines/train_vcnn.py --data "$DATA" --fold ramhead --save_dir "$OUT/vcnn" --workers "$WORKERS" \
      --resume 2>&1 | tee -a "$LOG/vcnn.log"
else
  echo "  finished: $OUT/vcnn/vcnn_best.pt"
fi

stamp "4/5 train VCNN-Residual"
$PY corrdiff/train_vcnn_residual.py --data "$DATA" --fold ramhead \
    --vcnn_ckpt "$OUT/vcnn/vcnn_best.pt" --save_dir "$OUT/residual" --workers "$WORKERS" \
    --resume 2>&1 | tee -a "$LOG/residual.log"

stamp "5/5 evaluate"
PYTHONPATH="$DDPM_SRC" $PY corrdiff/eval_windows.py --data "$DATA" --fold ramhead \
    --vcnn_ckpt "$OUT/vcnn/vcnn_best.pt" --residual_ckpt "$OUT/residual/residual_last.pt" \
    --gp_workers "$WORKERS" --out_dir "$LOG" 2>&1 | tee "$LOG/eval.log"
stamp "done"
