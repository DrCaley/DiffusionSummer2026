#!/bin/bash
# Experiment 02: the three remaining folds, experiment 01's recipe unchanged. From the repo
# root on the GPU box:
#   PY=/venv/main/bin/python DDPM_SRC=/workspace/DDPMLibrary/src WORKERS=6 bash experiments/exp02_other_folds/run.sh [fold ...]
# Default: north_passage east_bays west_edge, one after another, then the cross-fold analysis.
# The Ram Head fold is experiment 01's checkpoints (Models/exp01), re-scored here with the
# current evaluation code into results/exp02/ramhead. Safe to rerun: a finished V-CNN or
# evaluation is reused, a residual model resumes.
set -euo pipefail
PY=${PY:-python}
DDPM_SRC=${DDPM_SRC:-../DDPMLibrary/src}
WORKERS=${WORKERS:-6}          # data-loading and GP workers; keep below the box's CPU quota
DATA=Datasets/full_island
FOLDS=("$@")
[ ${#FOLDS[@]} -eq 0 ] && FOLDS=(north_passage east_bays west_edge)
mkdir -p results/exp02
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "dataset"
if [ ! -f "$DATA/meta.json" ]; then
  $PY data/build_full_island_dataset.py --out_dir "$DATA" --verify 2>&1 | tee results/exp02/build.log
elif [ ! -f "$DATA/fold_cases.json" ]; then     # experiment 01's build: add every fold's validation cases
  $PY data/build_full_island_dataset.py --out_dir "$DATA" --fold_cases_only 2>&1 | tee results/exp02/fold_cases.log
else
  echo "  exists: $DATA/meta.json, $DATA/fold_cases.json"
fi

stamp "ramhead: re-score experiment 01's checkpoints with the current code"
if [ ! -f results/exp02/ramhead/summary.json ]; then
  mkdir -p results/exp02/ramhead
  PYTHONPATH="$DDPM_SRC" $PY corrdiff/eval_windows.py --data "$DATA" --fold ramhead \
      --vcnn_ckpt Models/exp01/vcnn/vcnn_best.pt --residual_ckpt Models/exp01/residual/residual_last.pt \
      --gp_workers "$WORKERS" --out_dir results/exp02/ramhead 2>&1 | tee results/exp02/ramhead/eval.log
else
  echo "  finished: results/exp02/ramhead/summary.json"
fi

for FOLD in "${FOLDS[@]}"; do
  OUT=Models/exp02/$FOLD
  LOG=results/exp02/$FOLD
  mkdir -p "$OUT" "$LOG"

  stamp "$FOLD 1/4 check dataset rules"
  $PY tests/test_window_dataset.py --data "$DATA" --fold "$FOLD" --n 2000 2>&1 | tee "$LOG/test_window_dataset.log"

  stamp "$FOLD 2/4 train V-CNN"
  if ! grep -q "^done\.$" "$OUT/vcnn/train_vcnn.log" 2>/dev/null; then
    $PY baselines/train_vcnn.py --data "$DATA" --fold "$FOLD" --save_dir "$OUT/vcnn" --workers "$WORKERS" \
        --resume 2>&1 | tee -a "$LOG/vcnn.log"
  else
    echo "  finished: $OUT/vcnn/vcnn_best.pt"
  fi

  stamp "$FOLD 3/4 train VCNN-Residual"
  $PY corrdiff/train_vcnn_residual.py --data "$DATA" --fold "$FOLD" \
      --vcnn_ckpt "$OUT/vcnn/vcnn_best.pt" --save_dir "$OUT/residual" --workers "$WORKERS" \
      --resume 2>&1 | tee -a "$LOG/residual.log"

  stamp "$FOLD 4/4 evaluate"
  if [ ! -f "$LOG/summary.json" ]; then
    PYTHONPATH="$DDPM_SRC" $PY corrdiff/eval_windows.py --data "$DATA" --fold "$FOLD" \
        --vcnn_ckpt "$OUT/vcnn/vcnn_best.pt" --residual_ckpt "$OUT/residual/residual_last.pt" \
        --gp_workers "$WORKERS" --out_dir "$LOG" 2>&1 | tee "$LOG/eval.log"
  else
    echo "  finished: $LOG/summary.json"
  fi
done

stamp "cross-fold analysis"
if [ -f results/exp02/ramhead/summary.json ] && [ -f results/exp02/north_passage/summary.json ] \
   && [ -f results/exp02/east_bays/summary.json ] && [ -f results/exp02/west_edge/summary.json ]; then
  $PY experiments/exp02_other_folds/cross_fold.py 2>&1 | tee results/exp02/cross_fold.log
else
  echo "  skipped: needs all four folds in results/exp02/<fold>"
fi
stamp "done"
