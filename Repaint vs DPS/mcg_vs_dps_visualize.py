"""
mcg_vs_dps_visualize.py
========================
Side-by-side comparison images (Ground Truth | MCG pred | DPS pred, over
Robot Path | MCG error | DPS error) for a handful of seeds, both methods
at z=0.04. Reuses mcg_infer/dps_infer from run_z_sweep.py.

Usage:
    python mcg_vs_dps_visualize.py \\
        --pickle /workspace/DiffusionSummer2026/data.pickle \\
        --checkpoint /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \\
        --seeds 0 21 63 112 --T 1000 --stride 10 \\
        --out_dir results/mcg_vs_dps_images
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint
from repaint_infer import biased_walk_path
from run_z_sweep   import mcg_infer, dps_infer


# ── plotting helpers (same style as mcg_visualize.py) ──────────────────────

def rmse_ocean(pred, truth, ocean_mask):
    return float(np.sqrt(np.mean((pred[:, ocean_mask] - truth[:, ocean_mask]) ** 2)))


def _extent(H, W):
    return [-0.5, W - 0.5, -0.5, H - 0.5]


def plot_quiver(ax, field, land_mask, vmax_spd, title, step=2):
    H, W = land_mask.shape
    u  = field[0].T
    v  = field[1].T
    lm = land_mask.T
    speed = np.ma.masked_where(lm, np.sqrt(u ** 2 + v ** 2))

    im = ax.imshow(
        speed, origin="lower", cmap="cool", vmin=0, vmax=vmax_spd,
        extent=_extent(W, H), aspect="auto", zorder=0,
    )
    ax.imshow(
        lm, origin="lower",
        cmap=plt.matplotlib.colors.ListedColormap(["none", "black"]),
        extent=_extent(W, H), aspect="auto", zorder=1,
    )

    yq, xq = np.mgrid[0:W:step, 0:H:step]
    uq = u[::step, ::step]
    vq = v[::step, ::step]
    mask = ~lm[::step, ::step]
    ax.quiver(
        xq[mask], yq[mask], uq[mask], vq[mask],
        color="black", scale=12, width=0.003, zorder=2,
    )

    ax.set_xlim(-0.5, H - 0.5)
    ax.set_ylim(-0.5, W - 0.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title, fontsize=9)
    return im


def plot_path(ax, land_mask, path_mask, seed, n_path_pts):
    H, W = land_mask.shape
    lm   = land_mask.T
    ext  = _extent(W, H)

    ax.imshow(
        lm, origin="lower",
        cmap=plt.matplotlib.colors.ListedColormap(["white", "black"]),
        extent=ext, aspect="auto", zorder=0,
    )
    path_disp = path_mask.T.astype(float)
    ax.imshow(
        path_disp, origin="lower", cmap="Reds", alpha=0.8,
        extent=ext, aspect="auto", zorder=1, vmin=0, vmax=1,
    )

    ocean_p = Patch(facecolor="white",   edgecolor="gray", label="Ocean")
    path_p  = Patch(facecolor="#d62728",                   label="Path")
    land_p  = Patch(facecolor="black",                     label="Land")
    ax.legend(handles=[ocean_p, path_p, land_p], loc="upper right", fontsize=7)

    ax.set_xlim(-0.5, H - 0.5)
    ax.set_ylim(-0.5, W - 0.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Robot Path ({n_path_pts} cells, seed={seed})", fontsize=9)


def plot_error(ax, pred, truth, land_mask, vmax_err, title):
    H, W  = land_mask.shape
    err      = np.sqrt((pred[0] - truth[0]) ** 2 + (pred[1] - truth[1]) ** 2)
    err_disp = err.T.astype(float)
    lm       = land_mask.T
    err_disp[lm] = np.nan

    bg = np.zeros((W, H, 3))
    ax.imshow(bg, origin="lower", interpolation="nearest",
              extent=_extent(W, H), aspect="auto")

    norm = mcolors.Normalize(vmin=0, vmax=vmax_err)
    im = ax.imshow(err_disp, origin="lower", cmap="hot_r", norm=norm,
                   interpolation="nearest",
                   extent=_extent(W, H), aspect="auto")

    ax.set_xlim(-0.5, H - 0.5)
    ax.set_ylim(-0.5, W - 0.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title, fontsize=9)
    return im


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",      required=True)
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--seeds",       type=int, nargs="+", default=[0, 21, 63, 112])
    p.add_argument("--T",           type=int, default=1000)
    p.add_argument("--stride",      type=int, default=10)
    p.add_argument("--path_steps",  type=int, default=150)
    p.add_argument("--z",           type=float, default=0.04)
    p.add_argument("--out_dir",     default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(script_dir, "results", "mcg_vs_dps_images")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Device: {device}  seeds={args.seeds}")

    test_ds    = OceanCurrentDataset(args.pickle, split=2)
    land_mask  = test_ds.land_mask.numpy()
    ocean_mask = ~land_mask
    n_test     = len(test_ds)

    ckpt      = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch   = ckpt_args.get("base_ch",  64)
    time_dim  = ckpt_args.get("time_dim", 256)

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()

    schedule  = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std", 1.0)
    diffusion = DDPM(T=args.T, beta_schedule=schedule, noise_std=noise_std, device=device)

    print(f"Checkpoint: epoch={ckpt.get('epoch','?')}  "
          f"val_loss={ckpt.get('val_loss','?')}  schedule={schedule}  noise_std={noise_std:.5f}")

    for seed in args.seeds:
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()

        path_mask = biased_walk_path(land_mask, n_steps=args.path_steps, seed=seed)
        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        print(f"\n[seed={seed}]  test_idx={sample_idx}  Running MCG + DPS (z={args.z}) ...")

        torch.manual_seed(seed)
        pred_mcg = mcg_infer(model, diffusion, x0_obs, path_mask, land_mask,
                              device=device, stride=args.stride, step_size=args.z)
        rmse_mcg = rmse_ocean(pred_mcg, true_np, ocean_mask)

        torch.manual_seed(seed)
        pred_dps = dps_infer(model, diffusion, x0_obs, path_mask, land_mask,
                              device=device, stride=args.stride, step_size=args.z)
        rmse_dps = rmse_ocean(pred_dps, true_np, ocean_mask)

        print(f"  MCG RMSE={rmse_mcg:.4f}   DPS RMSE={rmse_dps:.4f}")

        spd_true = np.sqrt(true_np[0] ** 2 + true_np[1] ** 2)
        vmax_spd = float(np.percentile(spd_true[ocean_mask], 98))
        err_mcg  = np.sqrt((pred_mcg[0]-true_np[0])**2 + (pred_mcg[1]-true_np[1])**2)
        err_dps  = np.sqrt((pred_dps[0]-true_np[0])**2 + (pred_dps[1]-true_np[1])**2)
        vmax_err = float(np.percentile(
            np.concatenate([err_mcg[ocean_mask], err_dps[ocean_mask]]), 98))

        fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
        ckpt_name = os.path.basename(args.checkpoint)
        fig.suptitle(
            f"MCG vs DPS (z={args.z})  —  test sample {sample_idx}  seed={seed}  "
            f"checkpoint={ckpt_name}",
            fontsize=13, fontweight="bold"
        )

        im_spd = plot_quiver(axes[0, 0], true_np, land_mask, vmax_spd, "Ground Truth")
        plot_quiver(axes[0, 1], pred_mcg, land_mask, vmax_spd, f"MCG prediction\nRMSE={rmse_mcg:.4f}")
        plot_quiver(axes[0, 2], pred_dps, land_mask, vmax_spd, f"DPS prediction\nRMSE={rmse_dps:.4f}")
        fig.colorbar(im_spd, ax=axes[0, :], location="right", shrink=0.6, label="Speed", pad=0.01)

        plot_path(axes[1, 0], land_mask, path_mask, seed, int(path_mask.sum()))
        plot_error(axes[1, 1], pred_mcg, true_np, land_mask, vmax_err, f"MCG error (RMSE={rmse_mcg:.4f})")
        im_err = plot_error(axes[1, 2], pred_dps, true_np, land_mask, vmax_err, f"DPS error (RMSE={rmse_dps:.4f})")
        fig.colorbar(im_err, ax=axes[1, 1:], location="right", shrink=0.6, label="|error| speed", pad=0.01)

        out_path = os.path.join(out_dir, f"mcg_vs_dps_seed{seed}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved -> {out_path}")


if __name__ == "__main__":
    main()
