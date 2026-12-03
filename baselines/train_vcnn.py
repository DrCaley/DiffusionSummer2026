"""
Train the V-CNN mean on full-island windows, one fold (experiments 01 and 02).

Architecture is paper 1's V-CNN (`vcnn.VoronoiCNN`, base_ch 32, depth 3, 1,927,618
params). Inputs and targets use the dataset's std-only normalisation (velocity /
data_std), the same scale the residual model uses. Loss: MSE over ocean cells.
Adam, lr 1e-3 cosine-decayed per step to 1e-5, batch 32. The epoch with the lowest
validation-A loss is kept as vcnn_best.pt; vcnn_last.pt holds the resumable state.

    python baselines/train_vcnn.py --fold ramhead --save_dir Models/exp01/vcnn
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, ".."))
for _p in (_root, os.path.join(_root, "common"), _here):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from window_dataset import FullIsland, TrainWindows, CaseWindows
from vcnn import VoronoiCNN

MODEL_CONFIG = {"in_channels": 5, "out_channels": 2, "base_ch": 32, "depth": 3}


def masked_mse(pred, target, ocean):
    """Mean squared error over ocean cells and both components (normalised units)."""
    return ((pred - target) ** 2 * ocean).sum() / (2.0 * ocean.sum())


@torch.no_grad()
def evaluate(model, loader, device, data_std):
    """Pooled validation loss and vector RMSE (m/s) over every ocean cell of every case."""
    model.eval()
    se = 0.0
    cells = 0.0
    for b in loader:
        vin, tgt, oc = b["vin5"].to(device), b["target"].to(device), b["ocean"].to(device)
        pred = model(vin) * oc
        se += float((((pred - tgt) ** 2) * oc).sum())
        cells += float(oc.sum())
    return se / (2.0 * cells), float(np.sqrt(se / cells)) * data_std


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Datasets/full_island")
    p.add_argument("--fold", default="ramhead")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--samples_per_epoch", type=int, default=11639)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", default="Models/exp01/vcnn")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="2 epochs x 64 samples, 16 val cases")
    args = p.parse_args()
    if args.smoke:
        args.epochs, args.samples_per_epoch = 2, 64
    os.makedirs(args.save_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")

    isl = FullIsland(args.data)
    train = TrainWindows(isl, args.fold, args.samples_per_epoch)
    val = CaseWindows(isl, "val_a", fold=args.fold, limit=16 if args.smoke else None)
    tl = DataLoader(train, batch_size=args.batch, drop_last=True, num_workers=args.workers,
                    pin_memory=(device == "cuda"), persistent_workers=False)
    vl = DataLoader(val, batch_size=64, num_workers=args.workers)
    steps_per_epoch = len(train) // args.batch

    model = VoronoiCNN(**MODEL_CONFIG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps_per_epoch, eta_min=args.lr_min)
    start, best = 0, float("inf")
    last_path = os.path.join(args.save_dir, "vcnn_last.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        assert ck["dataset_id"] == isl.dataset_id and ck["fold"] == args.fold
        assert ck.get("val_cases_id", isl.val_cases_id) == isl.val_cases_id
        model.load_state_dict(ck["model_state"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); torch.set_rng_state(ck["torch_rng"])
        start, best = ck["epoch"] + 1, ck["best_val_loss"]

    logf = open(os.path.join(args.save_dir, "train_vcnn.log"), "a")

    def log(m):
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()

    log(f"V-CNN | dataset {isl.dataset_id} | val cases {isl.val_cases_id} | fold {args.fold} | device {device} | "
        f"params {sum(q.numel() for q in model.parameters()):,} | data_std {isl.data_std:.6f} | "
        f"train corners {len(train.c)} hours {len(train.h)} | val_a {len(val)} | args {vars(args)}")

    for ep in range(start, args.epochs):
        model.train()
        t0, run, nb = time.time(), 0.0, 0
        for b in tl:
            vin, tgt, oc = b["vin5"].to(device), b["target"].to(device), b["ocean"].to(device)
            loss = masked_mse(model(vin) * oc, tgt, oc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss)
            nb += 1
        vloss, vrmse = evaluate(model, vl, device, isl.data_std)
        is_best = vloss < best
        best = min(best, vloss)
        state = {"model_state": model.state_dict(), "model_config": MODEL_CONFIG,
                 "data_std": isl.data_std, "normalisation": "std_only",
                 "dataset_id": isl.dataset_id, "val_cases_id": isl.val_cases_id,
                 "fold": args.fold, "epoch": ep,
                 "val_loss": vloss, "val_rmse_vector_ms": vrmse, "best_val_loss": best,
                 "args": vars(args)}
        torch.save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "torch_rng": torch.get_rng_state()}, last_path)
        if is_best:
            torch.save(state, os.path.join(args.save_dir, "vcnn_best.pt"))
        log(f"epoch {ep:3d}  train {run / max(nb, 1):.5f}  val {vloss:.5f}  "
            f"val vector RMSE {vrmse:.4f} m/s  lr {sched.get_last_lr()[0]:.2e}  "
            f"({time.time() - t0:.0f}s, {nb} steps){'  *best' if is_best else ''}")
    log("done.")
    logf.close()


if __name__ == "__main__":
    main()
