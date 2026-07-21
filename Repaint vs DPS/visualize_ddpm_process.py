"""
visualize_ddpm_process.py
==========================
Illustrates one step of the DDPM reverse process on a single test sample:

  1. Forward-diffuse the ground-truth (u, v) field to timestep t:
         x_t ~ q(x_t | x_0) = sqrt(ab_t) * x0 + sqrt(1-ab_t) * noise
  2. Run the model once to predict the noise eps_hat = model(x_t, t), then
     recover the "cleaned up" estimate of x0 via Tweedie's formula:
         x0_hat = (x_t - sqrt(1-ab_t) * eps_hat) / sqrt(ab_t)

Saves three separate images:
  - noised_t{T}_seed{S}.png      — the noised vector field x_t
  - pred_noise_t{T}_seed{S}.png  — the model's predicted noise eps_hat
  - x0_estimate_t{T}_seed{S}.png — the model's single-step x0 estimate

Usage:
    python visualize_ddpm_process.py \\
        --pickle /root/ocean_ddpm/data_local.pickle \\
        --checkpoint /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \\
        --seed 0 --t 500 --T 1000 \\
        --out_dir results/ddpm_process
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint


def _ext(H, W):
    return [-0.5, W - 0.5, -0.5, H - 0.5]


def plot_field(field, land_mask, vmax_spd, title, out_path, step=2):
    H, W = land_mask.shape
    u, v = field[0].T, field[1].T
    lm   = land_mask.T
    speed = np.ma.masked_where(lm, np.sqrt(u**2 + v**2))

    fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
    im = ax.imshow(speed, origin="lower", cmap="cool", vmin=0, vmax=vmax_spd,
                   extent=_ext(W, H), aspect="auto", zorder=0)
    ax.imshow(lm, origin="lower",
              cmap=plt.matplotlib.colors.ListedColormap(["none", "black"]),
              extent=_ext(W, H), aspect="auto", zorder=1)

    yq, xq = np.mgrid[0:W:step, 0:H:step]
    mask = ~lm[::step, ::step]
    ax.quiver(xq[mask], yq[mask], u[::step, ::step][mask], v[::step, ::step][mask],
              color="black", scale=12, width=0.003, zorder=2)

    ax.set_xlim(-0.5, H - 0.5); ax.set_ylim(-0.5, W - 0.5)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Speed")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",      required=True)
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--seed",        type=int, default=0)
    p.add_argument("--t",           type=int, default=500, help="Diffusion timestep to noise to (0..T-1)")
    p.add_argument("--T",           type=int, default=1000)
    p.add_argument("--base_ch",     type=int, default=64)
    p.add_argument("--time_dim",    type=int, default=256)
    p.add_argument("--out_dir",     default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(script_dir, "results", "ddpm_process")
    os.makedirs(out_dir, exist_ok=True)

    test_ds   = OceanCurrentDataset(args.pickle, split=2)
    land_mask = test_ds.land_mask.numpy()
    n_test    = len(test_ds)

    ckpt      = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch   = ckpt_args.get("base_ch",  args.base_ch)
    time_dim  = ckpt_args.get("time_dim", args.time_dim)
    schedule  = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std", 1.0)

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    diffusion = DDPM(T=args.T, beta_schedule=schedule, device=device, noise_std=noise_std)

    print(f"Device     : {device}")
    print(f"Checkpoint : epoch={ckpt.get('epoch','?')}  schedule={schedule}  noise_std={noise_std:.5f}")
    print(f"t={args.t} / T={args.T}   alpha_bar_t={diffusion.alpha_bar[args.t].item():.5f}")

    sample_idx = args.seed % n_test
    x0_true = test_ds[sample_idx]
    true_np = x0_true.numpy()

    torch.manual_seed(args.seed)
    x0_t = x0_true.unsqueeze(0).to(device)
    t_vec = torch.full((1,), args.t, device=device, dtype=torch.long)

    with torch.no_grad():
        xt, _ = diffusion.q_sample(x0_t, t_vec)
        eps_hat = model(xt, t_vec)
        ab = diffusion.alpha_bar[args.t]
        x0_hat = ((xt - (1.0 - ab).sqrt() * eps_hat) / ab.sqrt()).clamp(-1.5, 1.5)

    xt_np      = xt.squeeze(0).cpu().numpy()
    eps_hat_np = eps_hat.squeeze(0).cpu().numpy()
    x0_hat_np  = x0_hat.squeeze(0).cpu().numpy()

    ocean = ~land_mask
    spd_true = np.sqrt(true_np[0]**2 + true_np[1]**2)
    vmax_spd = float(np.percentile(spd_true[ocean], 98))
    # noised field / predicted noise have different magnitude scales — scale separately
    spd_noised = np.sqrt(xt_np[0]**2 + xt_np[1]**2)
    vmax_noised = float(np.percentile(spd_noised[ocean], 98))
    spd_eps = np.sqrt(eps_hat_np[0]**2 + eps_hat_np[1]**2)
    vmax_eps = float(np.percentile(spd_eps[ocean], 98))

    tag = f"t{args.t}_seed{args.seed}"

    plot_field(
        xt_np, land_mask, vmax_noised,
        f"Noised field  x_t  (t={args.t}/{args.T}, seed={args.seed})",
        os.path.join(out_dir, f"noised_{tag}.png"),
    )
    plot_field(
        eps_hat_np, land_mask, vmax_eps,
        f"Predicted noise  eps_hat  (t={args.t}/{args.T}, seed={args.seed})",
        os.path.join(out_dir, f"pred_noise_{tag}.png"),
    )
    plot_field(
        x0_hat_np, land_mask, vmax_spd,
        f"Model x0 estimate  (from x_t, t={args.t}/{args.T}, seed={args.seed})",
        os.path.join(out_dir, f"x0_estimate_{tag}.png"),
    )


if __name__ == "__main__":
    main()
