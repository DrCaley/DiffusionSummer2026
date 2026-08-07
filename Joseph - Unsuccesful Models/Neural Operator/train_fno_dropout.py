"""
train_fno_dropout.py
======================
Trains the MC-dropout single-shot FNO (model_fno_dropout.FNODropout) as a
direct masked-reconstruction regressor — same task, same input construction,
and same precomputed-mask-pool speed trick as train_fno_hetero.py, but with
plain masked MSE loss (point-estimate output, no variance head) and dropout
active in every block.

Usage:
    python3 train_fno_dropout.py --pickle /root/ocean_ddpm/data_local.pickle \\
        --epochs 1000 --patience 20 --dropout_p 0.1
"""

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)


def _find_diffusion_dir(explicit=None):
    candidates = [explicit] if explicit else []
    candidates += [
        os.path.join(_SCRIPT_DIR, "..", "Repaint vs DPS"),
        os.path.join(_SCRIPT_DIR, "..", "Repaint_vs_DPS"),
        "/root/Repaint_vs_DPS",
    ]
    for d in candidates:
        if not d:
            continue
        d = os.path.abspath(d)
        if os.path.isfile(os.path.join(d, "dataset.py")):
            return d
    raise RuntimeError(f"Cannot find dataset.py — tried: {candidates}")


def parse_args():
    p = argparse.ArgumentParser(description="Train MC-dropout single-shot FNO.")
    p.add_argument("--pickle",         default="/root/ocean_ddpm/data_local.pickle")
    p.add_argument("--diffusion_dir",  default=None)
    p.add_argument("--epochs",         type=int,   default=1000)
    p.add_argument("--patience",       type=int,   default=20)
    p.add_argument("--batch",          type=int,   default=32)
    p.add_argument("--lr",             type=float, default=2e-4)
    p.add_argument("--width",          type=int,   default=64)
    p.add_argument("--modes1",         type=int,   default=16)
    p.add_argument("--modes2",         type=int,   default=16)
    p.add_argument("--n_layers",       type=int,   default=4)
    p.add_argument("--dropout_p",      type=float, default=0.1)
    p.add_argument("--path_steps",     type=int,   default=150)
    p.add_argument("--mask_pool_size", type=int,   default=4096)
    p.add_argument("--save_dir",       default=None)
    p.add_argument("--workers",        type=int,   default=0)
    p.add_argument("--ckpt_every",     type=int,   default=10)
    return p.parse_args()


def main():
    args = parse_args()

    diff_dir = _find_diffusion_dir(args.diffusion_dir)
    sys.path.insert(0, diff_dir)
    print(f"Using dataset helpers from: {diff_dir}")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from dataset             import OceanCurrentDataset
    from repaint_infer       import biased_walk_path
    from model_fno_dropout   import FNODropout, build_input

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.save_dir is None:
        args.save_dir = os.path.join(_SCRIPT_DIR, "checkpoints_fno_dropout")
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"Save dir   : {args.save_dir}")
    print(f"Dropout p  : {args.dropout_p}")

    # ---- Data ----
    train_ds = OceanCurrentDataset(args.pickle, split=0)
    val_ds   = OceanCurrentDataset(args.pickle, split=1)

    land_mask_np = train_ds.land_mask.numpy()
    ocean_t = torch.from_numpy(~land_mask_np).float()[None, None].to(device)

    print(f"Precomputing {args.mask_pool_size} random-walk masks (n_steps={args.path_steps})...")
    mask_pool = np.stack([
        biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=None)
        for _ in range(args.mask_pool_size)
    ])
    mask_pool_t = torch.from_numpy(mask_pool).float().to(device)
    print(f"Mask pool ready: {tuple(mask_pool_t.shape)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )

    # ---- Model ----
    model = FNODropout(
        in_ch=4, out_ch=2, width=args.width, modes1=args.modes1,
        modes2=args.modes2, n_layers=args.n_layers, dropout_p=args.dropout_p,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters : {n_params:,}")

    def make_batch_input(x0_batch):
        B, C, H, W = x0_batch.shape
        idx = torch.randint(0, mask_pool_t.shape[0], (B,), device=device)
        path_t = mask_pool_t[idx].unsqueeze(1)
        x0_obs = x0_batch * path_t
        ocean_b = ocean_t.expand(B, -1, -1, -1)
        return build_input(x0_obs, path_t, ocean_b)

    def masked_mse(pred, target):
        return F.mse_loss(pred * ocean_t, target * ocean_t)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-6,
    )

    best_val  = float("inf")
    best_name = "best_fno_dropout.pt"
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x0 in train_loader:
            x0 = x0.to(device)
            inp = make_batch_input(x0)
            pred = model(inp)
            loss = masked_mse(pred, x0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validation: dropout OFF (plain eval), matching how the "deterministic"
        # baseline will be evaluated later.
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x0 in val_loader:
                x0 = x0.to(device)
                inp = make_batch_input(x0)
                pred = model(inp)
                val_loss += masked_mse(pred, x0).item()
        val_loss /= len(val_loader)
        val_rmse = float(val_loss) ** 0.5

        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:4d}/{args.epochs} | train_mse={train_loss:.6f} | "
              f"val_mse={val_loss:.6f} | val_rmse={val_rmse:.5f} | lr={lr_now:.2e}", flush=True)

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(
                {"epoch": epoch, "model": model.state_dict(),
                 "val_loss": val_loss, "val_rmse": val_rmse, "args": vars(args)},
                os.path.join(args.save_dir, best_name),
            )
            print(f"  -> saved new best (val_mse={val_loss:.6f}, val_rmse={val_rmse:.5f})",
                  flush=True)
        else:
            epochs_no_improve += 1
            print(f"  no improvement for {epochs_no_improve}/{args.patience} epochs", flush=True)

        if epoch % args.ckpt_every == 0:
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "args": vars(args)},
                os.path.join(args.save_dir, f"ckpt_fno_dropout_epoch{epoch:04d}.pt"),
            )

        if epochs_no_improve >= args.patience:
            print(f"\nEarly stopping: no improvement for {args.patience} epochs. "
                  f"Best val MSE: {best_val:.6f}")
            break
    else:
        print(f"\nReached --epochs cap ({args.epochs}) without early stopping.")

    print(f"Training complete. Best val MSE: {best_val:.6f}")
    print(f"Best checkpoint: {args.save_dir}/{best_name}")


if __name__ == "__main__":
    main()
