"""
train_palette.py
=================
Palette-style conditional DDPM (Saharia et al. 2022, "Palette: Image-to-Image
Diffusion Models"): instead of training an unconditional denoiser and hacking
in the sparse observation at inference time (RePaint/DPS/DDNM/MCG/...), train
the denoiser to take the observation directly as input, so it learns
p(x0 | y, mask) end-to-end.

Conditioning channels concatenated onto xt before every model call:
    cond = [x0_obs (2ch, true values at path cells / 0 elsewhere), path_mask (1ch)]
  -> model input = 2 (xt) + 3 (cond) = 5 channels; output stays 2 channels
     (the denoising target is only u,v — conditioning channels are input-only).

A fresh biased_walk_path mask is drawn per sample via a precomputed mask pool
(same trick as Neural Operator/train_fno_hetero.py) to avoid the slow
non-vectorized path-generation loop dominating every batch.

Same optimizer/schedule/loss conventions as the original unconditional
training script (Stride/train.py): AdamW lr=2e-4, curl_div structural loss,
early stopping on validation loss plateau (patience-based, matching
Neural Operator/train_fno_hetero.py) rather than a fixed epoch count — trains
until the loss stops meaningfully improving and is just oscillating.

Usage:
    python3 train_palette.py --pickle /root/ocean_ddpm/data_local.pickle \\
        --epochs 300 --patience 20
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset       import OceanCurrentDataset
from diffusion     import DDPM, CURL_DIV_WEIGHT
from repaint_model import Repaint
from repaint_infer import biased_walk_path


def parse_args():
    p = argparse.ArgumentParser(description="Train Palette-style conditional DDPM.")
    p.add_argument("--pickle",        default="/root/ocean_ddpm/data_local.pickle")
    p.add_argument("--schedule",      default="linear", choices=["linear", "cosine", "geometric", "quadratic", "sigmoid"])
    p.add_argument("--epochs",        type=int,   default=300)
    p.add_argument("--patience",      type=int,   default=20)
    p.add_argument("--batch",         type=int,   default=32)
    p.add_argument("--lr",            type=float, default=2e-4)
    p.add_argument("--base_ch",       type=int,   default=64)
    p.add_argument("--time_dim",      type=int,   default=256)
    p.add_argument("--T",             type=int,   default=1000)
    p.add_argument("--path_steps",    type=int,   default=150)
    p.add_argument("--mask_pool_size", type=int,  default=4096)
    p.add_argument("--save_dir",      default=None)
    p.add_argument("--workers",       type=int,   default=0)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.save_dir is None:
        args.save_dir = os.path.join(script_dir, "checkpoints_palette")
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"Schedule   : {args.schedule}")
    print(f"Save dir   : {args.save_dir}", flush=True)

    # ---- Data ----
    train_ds = OceanCurrentDataset(args.pickle, split=0)
    val_ds   = OceanCurrentDataset(args.pickle, split=1)

    land_mask    = train_ds.land_mask.to(device)
    land_mask_np = train_ds.land_mask.numpy()
    ocean_t = (~land_mask).float()[None, None]

    ocean_pixels = train_ds.data[:, :, ~train_ds.land_mask]
    noise_std = float(ocean_pixels.std())
    print(f"noise_std  : {noise_std:.5f}  (ocean pixel std)")

    print(f"Precomputing {args.mask_pool_size} random-walk masks (n_steps={args.path_steps})...", flush=True)
    mask_pool = np.stack([
        biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=None)
        for _ in range(args.mask_pool_size)
    ])
    mask_pool_t = torch.from_numpy(mask_pool).float().to(device)  # (N_pool, H, W)
    print(f"Mask pool ready: {tuple(mask_pool_t.shape)}", flush=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )

    def make_cond(x0_batch):
        B = x0_batch.shape[0]
        idx = torch.randint(0, mask_pool_t.shape[0], (B,), device=device)
        path_t = mask_pool_t[idx].unsqueeze(1)          # (B,1,H,W)
        x0_obs = x0_batch * path_t
        return torch.cat([x0_obs, path_t], dim=1)        # (B,3,H,W)

    # ---- Model + diffusion ----
    model = Repaint(in_ch=2 + 3, out_ch=2, base_ch=args.base_ch, time_dim=args.time_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters : {n_params:,}", flush=True)

    diffusion = DDPM(T=args.T, beta_schedule=args.schedule, device=device, noise_std=noise_std)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-6,
    )

    best_val = float("inf")
    best_name = "best_model_palette.pt"
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        for x0 in train_loader:
            x0 = x0.to(device)
            cond = make_cond(x0)
            loss = diffusion.training_loss(model, x0, land_mask, cond=cond)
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
                cond = make_cond(x0)
                val_loss += diffusion.training_loss(model, x0, land_mask, cond=cond).item()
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
            "curl_div_weight": CURL_DIV_WEIGHT,
            "schedule": args.schedule,
            "args": {**vars(args), "in_ch": 2 + 3, "out_ch": 2, "cond_ch": 3},
        }

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(ckpt_data, os.path.join(args.save_dir, best_name))
            print(f"  -> saved new best (val={val_loss:.5f})", flush=True)
        else:
            epochs_no_improve += 1
            print(f"  no improvement for {epochs_no_improve}/{args.patience} epochs", flush=True)

        if epoch % 25 == 0:
            torch.save(ckpt_data, os.path.join(args.save_dir, f"ckpt_palette_epoch{epoch:04d}.pt"))

        if epochs_no_improve >= args.patience:
            print(f"\nEarly stopping: no improvement for {args.patience} epochs "
                  f"(loss has plateaued / is oscillating). Best val: {best_val:.5f}", flush=True)
            break
    else:
        print(f"\nReached --epochs cap ({args.epochs}) without early stopping.", flush=True)

    print(f"Training complete. Best val loss: {best_val:.5f}")
    print(f"Best checkpoint: {args.save_dir}/{best_name}")


if __name__ == "__main__":
    main()
