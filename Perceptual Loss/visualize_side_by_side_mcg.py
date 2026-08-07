"""
visualize_side_by_side_mcg.py
===============================
Multi-seed reconstruction comparison under MCG inference: for each seed, one
row of quiver panels
  Ground Truth | Robot Path | Linear-Baseline (MCG) | Linear-Perceptual (MCG)

Same MCG implementation as infer_compare_perceptual_vs_baseline_mcg.py.
Style matches visualize_side_by_side.py (speed-colored quiver, black land,
robot path overlay).

Usage:
    python visualize_side_by_side_mcg.py \\
        --pickle /workspace/DiffusionSummer2026/data.pickle \\
        --baseline_checkpoint   "/workspace/DiffusionSummer2026/Repaint vs DPS/best-model-linear-curldiv-gaussian/checkpoints_linear/best_model_linear.pt" \\
        --perceptual_checkpoint "/workspace/DiffusionSummer2026/Perceptual Loss/checkpoints_linear/best_model_linear.pt" \\
        --seeds 77 21 0 28 --T 1000 --stride 10 --path_steps 150 --step_size 0.04 \\
        --out side_by_side_mcg.png
"""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "utils"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "Repaint vs DPS", "best-model-linear-curldiv-gaussian"))
sys.path.insert(0, SCRIPT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint
from repaint_infer import biased_walk_path


# ── inference (MCG: DPS gradient + hard re-noised merge) ──────────────────────

def mcg_infer(model, diffusion, x0_known, path_mask, land_mask,
              device="cpu", stride=1, step_size=0.04):
    H, W       = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t    = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t     = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t    = 1.0 - land_t

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        xt_in = xt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        pred_noise = model(xt_in, t_vec)
        ab = diffusion.alpha_bar[t_int]
        x0_hat = (xt_in - (1.0 - ab).sqrt() * pred_noise) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        residual = known_t * (x0_hat - x0_known_t)
        norm_sq  = (residual ** 2).sum()
        grad     = torch.autograd.grad(norm_sq, xt_in)[0]

        with torch.no_grad():
            xt_unknown = diffusion.p_sample_step(model, xt_in.detach(), t_int, t_prev_int)
            norm = norm_sq.sqrt().item() + 1e-8
            xt_unknown = xt_unknown - (step_size / norm) * grad.detach()

            t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
            xt_known_noisy, _ = diffusion.q_sample(x0_known_t, t_prev_t)
            xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
            xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


def rmse_ocean(pred, truth, ocean_mask):
    return float(np.sqrt(np.mean((pred[:, ocean_mask] - truth[:, ocean_mask]) ** 2)))


# ── plotting helpers (matching visualize_side_by_side.py style) ───────────────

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
    ax.set_xticks([]); ax.set_yticks([])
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

    ax.set_xlim(-0.5, H - 0.5)
    ax.set_ylim(-0.5, W - 0.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Robot Path ({n_path_pts} cells, seed={seed})", fontsize=9)


# ── model loading ──────────────────────────────────────────────────────────────

def load_repaint(checkpoint_path, device):
    ckpt      = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch   = ckpt_args.get("base_ch",  64)
    time_dim  = ckpt_args.get("time_dim", 256)
    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    schedule  = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std", 1.0)
    return model, schedule, noise_std


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",                required=True)
    p.add_argument("--baseline_checkpoint",   required=True)
    p.add_argument("--perceptual_checkpoint", required=True)
    p.add_argument("--seeds",                 type=int, nargs="+", default=[77, 21, 0, 28])
    p.add_argument("--T",                     type=int, default=1000)
    p.add_argument("--stride",                type=int, default=10)
    p.add_argument("--path_steps",            type=int, default=150)
    p.add_argument("--step_size",             type=float, default=0.04)
    p.add_argument("--out",                   default="side_by_side_mcg.png")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    test_ds    = OceanCurrentDataset(args.pickle, split=2)
    land_mask  = test_ds.land_mask.numpy()
    ocean_mask = ~land_mask
    n_test     = len(test_ds)

    baseline_model,   baseline_schedule,   baseline_noise_std   = load_repaint(args.baseline_checkpoint, device)
    perceptual_model, perceptual_schedule, perceptual_noise_std = load_repaint(args.perceptual_checkpoint, device)

    baseline_diffusion   = DDPM(T=args.T, beta_schedule=baseline_schedule,
                                 noise_std=baseline_noise_std, device=device,
                                 perceptual_weight=0.0)
    perceptual_diffusion = DDPM(T=args.T, beta_schedule=perceptual_schedule,
                                 noise_std=perceptual_noise_std, device=device,
                                 perceptual_weight=0.0)

    n_rows = len(args.seeds)
    fig, axes = plt.subplots(n_rows, 4, figsize=(5.0 * 4, 4.6 * n_rows),
                              constrained_layout=True)
    if n_rows == 1:
        axes = axes[None, :]

    fig.suptitle(
        f"Linear-Baseline vs Linear-Perceptual  —  MCG z={args.step_size} reconstructions",
        fontsize=14, fontweight="bold"
    )

    im_spd = None
    for row, seed in enumerate(args.seeds):
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()

        path_mask = biased_walk_path(land_mask, n_steps=args.path_steps, seed=seed)
        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        pred_base = mcg_infer(baseline_model, baseline_diffusion, x0_obs, path_mask,
                               land_mask, device=device, stride=args.stride, step_size=args.step_size)
        pred_perc = mcg_infer(perceptual_model, perceptual_diffusion, x0_obs, path_mask,
                               land_mask, device=device, stride=args.stride, step_size=args.step_size)

        rmse_base = rmse_ocean(pred_base, true_np, ocean_mask)
        rmse_perc = rmse_ocean(pred_perc, true_np, ocean_mask)

        spd_true = np.sqrt(true_np[0] ** 2 + true_np[1] ** 2)
        vmax_spd = float(np.percentile(spd_true[ocean_mask], 98))

        print(f"seed={seed:4d}  sample={sample_idx:4d}  "
              f"baseline_rmse={rmse_base:.4f}  perceptual_rmse={rmse_perc:.4f}  "
              f"winner={'Perceptual' if rmse_perc < rmse_base else 'Baseline'}")

        im_spd = plot_quiver(axes[row, 0], true_np, land_mask, vmax_spd,
                              f"Ground Truth\nseed={seed} (sample {sample_idx})")
        plot_path(axes[row, 1], land_mask, path_mask, seed, int(path_mask.sum()))
        plot_quiver(axes[row, 2], pred_base, land_mask, vmax_spd,
                    f"Linear-Baseline\nRMSE={rmse_base:.4f}")
        plot_quiver(axes[row, 3], pred_perc, land_mask, vmax_spd,
                    f"Linear-Perceptual\nRMSE={rmse_perc:.4f}")

    fig.colorbar(im_spd, ax=axes[:, :], location="right", shrink=0.5,
                 label="Speed", pad=0.01)

    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
