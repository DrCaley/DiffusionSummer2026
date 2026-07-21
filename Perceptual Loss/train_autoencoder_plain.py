"""
Train RepaintAutoencoderPlain as a denoising autoencoder on FULL ocean
current fields — no sparse-observation mask, no mask-channel input hack.
Input is x0 + small random Gaussian noise; target is clean x0.

Rationale: the perceptual-loss encoder (perceptual_loss.py) is always fed
complete fields, but the original RepaintAutoencoder was trained on a
different task (sparse-observation inpainting, mask_ratio 1-6%) and carries
an unused mask-channel input as a result. This variant matches the encoder's
architecture/objective directly to its actual downstream use: reconstructing
full 2-channel (u, v) fields. Denoising (rather than plain x0->x0
autoencoding) is used specifically because the architecture's skip
connections make a trivial identity shortcut trivially achievable on a plain
reconstruction objective — noise forces the network to actually use its
bottleneck features.

Where shapes match (everything except enc0's first conv, which depends on
input channel count: 3 for the original masked variant, 2 here), weights are
initialized from Autoencoder Cascade/best_model_autoencoder.pt as a warm
start.

Usage (run from workspace root):
    python "Perceptual Loss/train_autoencoder_plain.py"
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ae_model_plain import RepaintAutoencoderPlain
from dataset import OceanCurrentDataset
from loss_functions import curl_div_loss, DEFAULT_WEIGHTS


def parse_args():
    p = argparse.ArgumentParser(description="Train RepaintAutoencoderPlain as a full-field denoising autoencoder.")
    p.add_argument("--pickle", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data.pickle"))
    p.add_argument("--init_from", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "Autoencoder Cascade", "best_model_autoencoder.pt"),
        help="Partial warm-start: loads all shape-matching weights (everything but enc0).")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--save_dir", default=None,
                    help="Defaults to Perceptual Loss/checkpoints_autoencoder_plain/")
    p.add_argument("--resume", default=None)
    p.add_argument("--noise_frac_min", type=float, default=0.05,
                    help="Min added-noise std as a fraction of ocean-pixel data std.")
    p.add_argument("--noise_frac_max", type=float, default=0.3,
                    help="Max added-noise std as a fraction of ocean-pixel data std.")
    p.add_argument("--curl_div_weight", type=float, default=DEFAULT_WEIGHTS["curl_div"])
    return p.parse_args()


def _extract_x0(batch, device):
    if isinstance(batch, (list, tuple)):
        return batch[0].to(device)
    return batch.to(device)


def _noisy_input(x0: torch.Tensor, ocean: torch.Tensor, data_std: float, args) -> torch.Tensor:
    frac = torch.empty(1, device=x0.device).uniform_(args.noise_frac_min, args.noise_frac_max).item()
    noise = torch.randn_like(x0) * (frac * data_std)
    return (x0 + noise) * ocean


def train_step(model, x0, ocean, data_std, optimizer, args):
    model.train()
    inp = _noisy_input(x0, ocean, data_std, args)
    pred = model(inp)

    recon = F.mse_loss(pred * ocean, x0 * ocean)
    cd = curl_div_loss(pred, x0, ocean)
    loss = recon + args.curl_div_weight * cd

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def val_step(model, x0, ocean, data_std, args):
    model.eval()
    inp = _noisy_input(x0, ocean, data_std, args)
    pred = model(inp)

    recon = F.mse_loss(pred * ocean, x0 * ocean)
    cd = curl_div_loss(pred, x0, ocean)
    loss = recon + args.curl_div_weight * cd
    return float(loss.item())


def _partial_load(model, checkpoint_path, device):
    """Load all weights except enc0 (shape mismatch: 3-channel vs 2-channel input)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    filtered = {k: v for k, v in state.items() if not k.startswith("enc0.")}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    loaded = len(filtered) - len(unexpected)
    print(f"Partial warm-start: loaded {loaded}/{len(filtered)} tensors from {checkpoint_path} "
          f"(enc0 excluded, shape mismatch: in_ch 3->2)")


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.save_dir is None:
        args.save_dir = os.path.join(script_dir, "checkpoints_autoencoder_plain")
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Device          : {device}")
    print(f"Save dir        : {args.save_dir}")
    print(f"Noise frac      : [{args.noise_frac_min}, {args.noise_frac_max}] * data_std")
    print(f"curl_div_weight : {args.curl_div_weight}")

    train_ds = OceanCurrentDataset(args.pickle, split=0)
    val_ds = OceanCurrentDataset(args.pickle, split=1)
    land_mask = train_ds.land_mask.to(device)
    ocean = (~land_mask).float()[None, None]

    ocean_pixels = train_ds.data[:, :, ~train_ds.land_mask]
    data_std = float(ocean_pixels.std())
    print(f"data_std        : {data_std:.5f}  (ocean pixel std)")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    model = RepaintAutoencoderPlain(in_ch=2, out_ch=2, base_ch=args.base_ch).to(device)
    print(f"Parameters      : {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    start_epoch = 0
    best_val = float("inf")
    patience_ctr = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "val_loss" in ckpt:
            best_val = ckpt["val_loss"]
        start_epoch = ckpt.get("epoch", 0)
        print(f"Resumed from epoch {start_epoch}, best_val={best_val:.5f}")
    elif args.init_from:
        _partial_load(model, args.init_from, device)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_loss = 0.0
        for batch in train_loader:
            x0 = _extract_x0(batch, device)
            train_loss += train_step(model, x0, ocean, data_std, optimizer, args)
        train_loss /= len(train_loader)

        val_loss = 0.0
        for batch in val_loader:
            x0 = _extract_x0(batch, device)
            val_loss += val_step(model, x0, ocean, data_std, args)
        val_loss /= len(val_loader)

        scheduler.step()
        print(f"Epoch {epoch:4d}/{args.epochs} | train={train_loss:.5f} | val={val_loss:.5f}")

        ckpt_data = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "val_loss": val_loss,
            "args": vars(args),
        }

        if val_loss < best_val:
            best_val = val_loss
            patience_ctr = 0
            torch.save(ckpt_data, os.path.join(args.save_dir, "best_model_autoencoder_plain.pt"))
        else:
            patience_ctr += 1

        if args.patience > 0 and patience_ctr >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    print(f"\nTraining complete. Best val loss: {best_val:.5f}")
    print(f"Best checkpoint : {args.save_dir}/best_model_autoencoder_plain.pt")


if __name__ == "__main__":
    main()
