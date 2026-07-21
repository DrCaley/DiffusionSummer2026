"""
run_3methods_real_trajectory.py
================================
Runs MCG z=0.04, DPS z=0.04, and DDIM+DPS e1 z=0.04 on a single real
observation path (built from an actual lat/lon/u/v trajectory, mapped onto
the model's 94x44 grid via nearest-neighbor lat/lon lookup), instead of the
synthetic biased_walk_path used elsewhere in this folder.

Inputs (produced offline from the raw trajectory + the stjohn .mat lat/lon
grids — see map_trajectory.py):
  --path_mask   (94,44) bool   .npy — True at grid cells visited by the track
  --x0_known    (2,94,44) float32 .npy — observed u,v at those cells, 0 elsewhere
  --true_field  optional (2,94,44) float32 .npy — best-matching real field
                snapshot for RMSE reference (NOT a held-out ground truth if it
                falls inside the training time range — see caller's note)

Usage:
    python run_3methods_real_trajectory.py \\
        --pickle /root/ocean_ddpm/data_local.pickle \\
        --checkpoint /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \\
        --path_mask real_trajectory/path_mask.npy \\
        --x0_known  real_trajectory/x0_known.npy \\
        --true_field real_trajectory/true_field_candidate.npy \\
        --T 1000 --stride 10 --out_dir results/real_trajectory
"""

import argparse
import os
import sys
import time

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

METHODS = ["MCG z=0.04", "DPS z=0.04", "DDIM+DPS e1 z=0.04"]


def _masks(x0_known, path_mask, land_mask, device):
    H, W = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t  = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t = 1.0 - land_t
    return H, W, x0_known_t, known_t, ocean_t


def mcg_infer(model, diffusion, x0_known, path_mask, land_mask,
              device="cpu", stride=1, step_size=0.04):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)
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


def dps_infer(model, diffusion, x0_known, path_mask, land_mask,
              device="cpu", stride=1, step_size=0.04):
    H, W, x0_kn_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)
    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        xt_in = xt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        eps   = model(xt_in, t_vec)
        ab    = diffusion.alpha_bar[t_int]
        x0h   = ((xt_in - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1.5, 1.5)
        nsq   = (known_t * (x0h - x0_kn_t) ** 2).sum()
        grad  = torch.autograd.grad(nsq, xt_in)[0]

        with torch.no_grad():
            xt = diffusion.p_sample_step(model, xt_in.detach(), t_int, t_prev_int)
            xt = (xt - (step_size / (nsq.sqrt().item() + 1e-8)) * grad.detach()) * ocean_t

    return xt.squeeze(0).cpu().numpy()


def ddim_dps_infer(model, diffusion, x0_known, path_mask, land_mask,
                    device="cpu", stride=1, eta=1.0, step_size=0.04):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)
    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        t_vec    = torch.full((1,), t_int,      device=device, dtype=torch.long)
        t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)

        xt_in = xt.detach().requires_grad_(True)
        eps_hat = model(xt_in, t_vec)

        ab      = diffusion.alpha_bar[t_int]
        ab_prev = (diffusion.alpha_bar[t_prev_int]
                   if t_prev_int > 0 else torch.tensor(1.0, device=device))

        x0_hat = (xt_in - (1.0 - ab).sqrt() * eps_hat) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        residual = known_t * (x0_hat - x0_known_t)
        norm_sq  = (residual ** 2).sum()
        grad     = torch.autograd.grad(norm_sq, xt_in)[0]

        with torch.no_grad():
            if t_int == 0:
                x_unknown = x0_hat.detach()
            else:
                ratio    = (1.0 - ab_prev) / (1.0 - ab)
                coeff    = (1.0 - ab / ab_prev).clamp(min=0.0)
                sigma_t  = eta * (ratio * coeff).sqrt()
                eps_coeff = (1.0 - ab_prev - sigma_t ** 2).clamp(min=0.0).sqrt()

                x_unknown = (ab_prev.sqrt() * x0_hat.detach()
                             + eps_coeff * eps_hat.detach())
                if eta > 0.0:
                    x_unknown = (x_unknown
                                 + sigma_t * torch.randn_like(xt) * diffusion.noise_std)

            norm = norm_sq.sqrt().item() + 1e-8
            x_unknown = x_unknown - (step_size / norm) * grad.detach()

            xt_known_noisy, _ = diffusion.q_sample(x0_known_t, t_prev_t)
            xt = known_t * xt_known_noisy + (1.0 - known_t) * x_unknown
            xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ── plotting ──────────────────────────────────────────────────────────────────

def _ext(H, W):
    return [-0.5, W - 0.5, -0.5, H - 0.5]


def plot_quiver(ax, field, land_mask, vmax_spd, title, step=2):
    H, W  = land_mask.shape
    u, v  = field[0].T, field[1].T
    lm    = land_mask.T
    speed = np.ma.masked_where(lm, np.sqrt(u**2 + v**2))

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
    ax.set_title(title, fontsize=9)
    return im


def plot_path(ax, land_mask, path_mask, n_pts):
    H, W = land_mask.shape
    ext  = _ext(W, H)
    lm   = land_mask.T
    pm   = path_mask.T.astype(float)

    ax.imshow(lm, origin="lower",
              cmap=plt.matplotlib.colors.ListedColormap(["white", "black"]),
              extent=ext, aspect="auto", zorder=0)
    ax.imshow(pm, origin="lower", cmap="Reds", alpha=0.8,
              extent=ext, aspect="auto", zorder=1, vmin=0, vmax=1)

    ax.legend(handles=[
        Patch(facecolor="white",   edgecolor="gray", label="Ocean"),
        Patch(facecolor="#d62728",                   label="Path"),
        Patch(facecolor="black",                     label="Land"),
    ], loc="upper right", fontsize=7)

    ax.set_xlim(-0.5, H - 0.5); ax.set_ylim(-0.5, W - 0.5)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(f"Real Trajectory  ({n_pts} cells)", fontsize=9)


def plot_error(ax, pred, truth, land_mask, vmax_err, title):
    H, W  = land_mask.shape
    err   = np.sqrt((pred[0]-truth[0])**2 + (pred[1]-truth[1])**2)
    ed    = err.T.astype(float)
    ed[land_mask.T] = np.nan

    ax.imshow(np.zeros((W, H, 3)), origin="lower",
              extent=_ext(W, H), aspect="auto")
    im = ax.imshow(ed, origin="lower", cmap="hot_r",
                   norm=mcolors.Normalize(0, vmax_err),
                   extent=_ext(W, H), aspect="auto")

    ax.set_xlim(-0.5, H - 0.5); ax.set_ylim(-0.5, W - 0.5)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title, fontsize=9)
    return im


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",      required=True)
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--path_mask",   required=True)
    p.add_argument("--x0_known",    required=True)
    p.add_argument("--true_field",  default=None)
    p.add_argument("--T",           type=int, default=1000)
    p.add_argument("--stride",      type=int, default=10)
    p.add_argument("--base_ch",     type=int, default=64)
    p.add_argument("--time_dim",    type=int, default=256)
    p.add_argument("--step_size",   type=float, default=0.04)
    p.add_argument("--out_dir",     default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(script_dir, "results", "real_trajectory")
    os.makedirs(out_dir, exist_ok=True)

    test_ds   = OceanCurrentDataset(args.pickle, split=2)
    land_mask = test_ds.land_mask.numpy()   # canonical land mask used by this pipeline
    ocean_mask = ~land_mask

    path_mask = np.load(args.path_mask).astype(bool)
    x0_known_np = np.load(args.x0_known).astype(np.float32)

    n_on_land = int((path_mask & land_mask).sum())
    if n_on_land:
        print(f"WARNING: {n_on_land} path cells fall on land under the canonical "
              f"land_mask — zeroing them out.")
        path_mask = path_mask & ocean_mask
        x0_known_np = x0_known_np * path_mask[None]

    x0_known = torch.from_numpy(x0_known_np)

    true_field = None
    if args.true_field:
        true_field = np.load(args.true_field).astype(np.float32)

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
    ckpt_name = os.path.basename(args.checkpoint)

    print(f"Device      : {device}")
    print(f"Checkpoint  : epoch={ckpt.get('epoch','?')}  schedule={schedule}  noise_std={noise_std:.5f}")
    print(f"Path cells  : {int(path_mask.sum())}")
    print(f"T={args.T}  stride={args.stride}  step_size={args.step_size}\n", flush=True)

    preds = {}
    rmses = {}
    times = {}

    for name, fn, kwargs in [
        ("MCG z=0.04",         mcg_infer,      dict(step_size=args.step_size)),
        ("DPS z=0.04",         dps_infer,      dict(step_size=args.step_size)),
        ("DDIM+DPS e1 z=0.04", ddim_dps_infer, dict(eta=1.0, step_size=args.step_size)),
    ]:
        t0 = time.perf_counter()
        pred = fn(model, diffusion, x0_known, path_mask, land_mask,
                  device=device, stride=args.stride, **kwargs)
        t = time.perf_counter() - t0
        preds[name] = pred
        times[name] = t
        if true_field is not None:
            rmse = float(np.sqrt(np.mean(
                (pred[:, ocean_mask] - true_field[:, ocean_mask]) ** 2)))
            rmses[name] = rmse
            print(f"  {name:<20}: RMSE={rmse:.4f}  t={t:.1f}s", flush=True)
        else:
            print(f"  {name:<20}: t={t:.1f}s (no ground truth provided)", flush=True)

    # ── save raw predictions
    for name, pred in preds.items():
        key = name.replace(" ", "_").replace("=", "")
        np.save(os.path.join(out_dir, f"pred_{key}.npy"), pred)

    # ── comparison image
    ocean = ocean_mask
    if true_field is not None:
        spd_true = np.sqrt(true_field[0]**2 + true_field[1]**2)
        vmax_spd = float(np.percentile(spd_true[ocean], 98))
    else:
        all_spd = np.concatenate([np.sqrt(p[0][ocean]**2 + p[1][ocean]**2) for p in preds.values()])
        vmax_spd = float(np.percentile(all_spd, 98))

    ncols = (1 if true_field is not None else 0) + len(METHODS)
    fig, axes = plt.subplots(2, ncols, figsize=(5.5 * ncols, 5.0 * 2), constrained_layout=True)
    fig.suptitle(
        f"Real trajectory reconstruction  |  {ckpt_name}  (T={args.T}/stride={args.stride})",
        fontsize=12, fontweight="bold"
    )

    col = 0
    im_spd = None
    if true_field is not None:
        im_spd = plot_quiver(axes[0, col], true_field, land_mask, vmax_spd,
                              "Ground Truth (best-matching field snapshot)")
        col += 1
    for name in METHODS:
        title = f"{name}"
        if name in rmses:
            title += f"\nRMSE={rmses[name]:.4f}"
        im = plot_quiver(axes[0, col], preds[name], land_mask, vmax_spd, title)
        if im_spd is None:
            im_spd = im
        col += 1
    fig.colorbar(im_spd, ax=axes[0, :], location="right", shrink=0.6, label="Speed", pad=0.01)

    col = 0
    plot_path(axes[1, col], land_mask, path_mask, int(path_mask.sum()))
    col += 1
    im_err = None
    if true_field is not None:
        errs = np.concatenate([
            np.sqrt((preds[m][0]-true_field[0])**2 + (preds[m][1]-true_field[1])**2)[ocean]
            for m in METHODS
        ])
        vmax_err = float(np.percentile(errs, 98))
        for name in METHODS:
            im_err = plot_error(axes[1, col], preds[name], true_field, land_mask, vmax_err,
                                 f"Error  (RMSE={rmses[name]:.4f})")
            col += 1
        fig.colorbar(im_err, ax=axes[1, 1:], location="right", shrink=0.6, label="|error| speed", pad=0.01)
    else:
        for k, name in enumerate(METHODS):
            axes[1, col + k].axis("off")
            axes[1, col + k].set_title("No ground truth available", fontsize=9)

    img_path = os.path.join(out_dir, "real_trajectory_comparison.png")
    fig.savefig(img_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved comparison image -> {img_path}")

    # ── summary
    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("Real trajectory reconstruction — MCG / DPS / DDIM+DPS e1, z=0.04\n")
        f.write(f"Checkpoint : {args.checkpoint}\n")
        f.write(f"T={args.T}  stride={args.stride}\n")
        f.write(f"Path cells : {int(path_mask.sum())}\n\n")
        f.write(f"{'Method':<22} {'RMSE':>10} {'Time(s)':>10}\n")
        f.write("-" * 45 + "\n")
        for name in METHODS:
            rmse_s = f"{rmses[name]:.4f}" if name in rmses else "n/a"
            f.write(f"{name:<22} {rmse_s:>10} {times[name]:>10.2f}\n")
        if true_field is None:
            f.write("\nNo ground truth field was provided — RMSE not computed.\n")
    print(f"Summary saved -> {summary_path}")


if __name__ == "__main__":
    main()
