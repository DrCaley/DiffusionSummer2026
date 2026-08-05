"""
train_flow_matching.py
=======================
Trains a fresh Repaint UNet from scratch under the flow-matching objective
(flow_matching.py) instead of the DDPM epsilon-prediction objective — same
architecture/backbone size as the original DDPM checkpoint, same
optimizer/early-stopping conventions as train_palette.py, but a different
training target (straight-line-path velocity instead of noise).

Usage:
    python3 train_flow_matching.py --pickle /root/ocean_ddpm/data_local.pickle \\
        --epochs 300 --patience 20
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import DataLoader

from dataset        import OceanCurrentDataset
from repaint_model  import Repaint
from flow_matching  import FlowMatching


def parse_args():
    p = argparse.ArgumentParser(description="Train a flow-matching model.")
    p.add_argument("--pickle",   default="/root/ocean_ddpm/data_local.pickle")
    p.add_argument("--epochs",   type=int,   default=300)
    p.add_argument("--patience", type=int,   default=20)
    p.add_argument("--batch",    type=int,   default=32)
    p.add_argument("--lr",       type=float, default=2e-4)
    p.add_argument("--base_ch",  type=int,   default=64)
    p.add_argument("--time_dim", type=int,   default=256)
    p.add_argument("--t_scale",  type=float, default=1000.0)
    p.add_argument("--save_dir", default=None)
    p.add_argument("--workers",  type=int,   default=0)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = args.save_dir or os.path.join(script_dir, "checkpoints_flow_matching")
    os.makedirs(save_dir, exist_ok=True)

    print(f"Device   : {device}")
    print(f"Save dir : {save_dir}", flush=True)

    # ---- Data ----
    train_ds = OceanCurrentDataset(args.pickle, split=0)
    val_ds   = OceanCurrentDataset(args.pickle, split=1)
    land_mask = train_ds.land_mask.to(device)

    ocean_pixels = train_ds.data[:, :, ~train_ds.land_mask]
    noise_std = float(ocean_pixels.std())
    print(f"noise_std: {noise_std:.5f}  (ocean pixel std)")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=(device == "cuda"))
    val_loader   = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                              num_workers=args.workers, pin_memory=(device == "cuda"))

    # ---- Model + flow matching objective ----
    model = Repaint(in_ch=2, base_ch=args.base_ch, time_dim=args.time_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}", flush=True)

    fm = FlowMatching(noise_std=noise_std, device=device, t_scale=args.t_scale)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-6,
    )

    best_val = float("inf")
    best_name = "best_flow_matching_model.pt"
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        for x0 in train_loader:
            x0 = x0.to(device)
            loss = fm.training_loss(model, x0, land_mask)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x0 in val_loader:
                x0 = x0.to(device)
                val_loss += fm.training_loss(model, x0, land_mask).item()
        val_loss /= len(val_loader)

        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.perf_counter() - t0

        print(f"Epoch {epoch:4d}/{args.epochs} | train={train_loss:.5f} | val={val_loss:.5f} | "
              f"lr={lr_now:.2e} | {dt:.1f}s", flush=True)

        ckpt_data = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss": val_loss,
            "noise_std": noise_std,
            "t_scale": args.t_scale,
            "args": {**vars(args), "in_ch": 2, "out_ch": 2},
        }

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(ckpt_data, os.path.join(save_dir, best_name))
            print(f"  -> saved new best (val={val_loss:.5f})", flush=True)
        else:
            epochs_no_improve += 1
            print(f"  no improvement for {epochs_no_improve}/{args.patience} epochs", flush=True)

        if epoch % 25 == 0:
            torch.save(ckpt_data, os.path.join(save_dir, f"ckpt_flow_matching_epoch{epoch:04d}.pt"))

        if epochs_no_improve >= args.patience:
            print(f"\nEarly stopping: no improvement for {args.patience} epochs. "
                  f"Best val: {best_val:.5f}", flush=True)
            break
    else:
        print(f"\nReached --epochs cap ({args.epochs}) without early stopping.", flush=True)

    print(f"Training complete. Best val loss: {best_val:.5f}")
    print(f"Best checkpoint: {save_dir}/{best_name}")


if __name__ == "__main__":
    main()
