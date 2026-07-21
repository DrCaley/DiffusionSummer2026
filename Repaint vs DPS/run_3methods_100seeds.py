"""
run_3methods_100seeds.py
=========================
Benchmarks exactly 3 posterior-sampling methods over 100 seeds:
  - MCG          z=0.04   (Chung et al. 2022, manifold-constraint gradient + hard re-noise merge, r=1)
  - DPS          z=0.04   (Chung et al. 2022, ancestral p_sample_step + DPS gradient correction)
  - DDIM+DPS e1  z=0.04   (Song et al. 2021 DDIM backbone, eta=1, with DPS gradient correction)

MCG and DDIM+DPS implementations are copied verbatim from run_new_inverse_methods.py
and run_ddim_dps.py respectively so results are directly comparable to prior runs.

Usage:
    python run_3methods_100seeds.py \\
        --pickle /root/ocean_ddpm/data_local.pickle \\
        --checkpoint /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \\
        --T 1000 --stride 10 --n_seeds 100 \\
        --out_dir results/3methods_100seeds_T1000_s10
"""

import argparse
import csv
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
from repaint_infer import biased_walk_path

METHODS = ["MCG z=0.04", "DPS z=0.04", "DDIM+DPS e1 z=0.04"]


def compute_metrics(pred, true_np, ocean_mask):
    """Vector RMSE, magnitude (speed) RMSE, and mean angular error (degrees)
    between a prediction and the true (u, v) field, over ocean cells only."""
    eps = 1e-8
    rmse = float(np.sqrt(np.mean((pred[:, ocean_mask] - true_np[:, ocean_mask]) ** 2)))

    speed_pred = np.sqrt(pred[0] ** 2 + pred[1] ** 2)
    speed_true = np.sqrt(true_np[0] ** 2 + true_np[1] ** 2)
    mag_rmse = float(np.sqrt(np.mean(
        (speed_pred[ocean_mask] - speed_true[ocean_mask]) ** 2)))

    dot = pred[0] * true_np[0] + pred[1] * true_np[1]
    cos_theta = dot / (speed_pred * speed_true + eps)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta_deg = np.degrees(np.arccos(cos_theta))
    angle_mean = float(np.mean(theta_deg[ocean_mask]))

    return rmse, mag_rmse, angle_mean


def _masks(x0_known, path_mask, land_mask, device):
    H, W = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t  = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t = 1.0 - land_t
    return H, W, x0_known_t, known_t, ocean_t


# ──────────────────────────────────────────────────────────────────────────────
# MCG — DPS gradient correction + hard re-noised merge, r=1 (from run_new_inverse_methods.py)
# ──────────────────────────────────────────────────────────────────────────────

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


# ──────────────────────────────────────────────────────────────────────────────
# DPS — ancestral p_sample_step + gradient correction (from infer_batch_3methods.py)
# ──────────────────────────────────────────────────────────────────────────────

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


# ──────────────────────────────────────────────────────────────────────────────
# DDIM+DPS eta=1 — (from run_ddim_dps.py)
# ──────────────────────────────────────────────────────────────────────────────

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


# ──────────────────────────────────────────────────────────────────────────────
# Plotting (first seed only)
# ──────────────────────────────────────────────────────────────────────────────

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


def plot_path(ax, land_mask, path_mask, seed, n_pts):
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
    ax.set_title(f"Robot Path  ({n_pts} cells, seed={seed})", fontsize=9)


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


def save_comparison(true_np, preds, land_mask, path_mask, seed, sample_idx,
                     rmses, ckpt_name, T, stride, out_path):
    ocean = ~land_mask
    spd_true = np.sqrt(true_np[0]**2 + true_np[1]**2)
    vmax_spd = float(np.percentile(spd_true[ocean], 98))

    errs = np.concatenate([
        np.sqrt((p[0]-true_np[0])**2 + (p[1]-true_np[1])**2)[ocean] for p in preds
    ])
    vmax_err = float(np.percentile(errs, 98))

    ncols = 1 + len(preds)
    fig, axes = plt.subplots(2, ncols, figsize=(5.5 * ncols, 5.0 * 2),
                             constrained_layout=True)
    fig.suptitle(
        f"Test sample {sample_idx}  —  seed={seed}  |  {ckpt_name}"
        f"  (T={T}/stride={stride}, biased_walk_path)",
        fontsize=12, fontweight="bold"
    )

    im_spd = plot_quiver(axes[0, 0], true_np, land_mask, vmax_spd, "Ground Truth")
    for k, (m, p, r) in enumerate(zip(METHODS, preds, rmses)):
        plot_quiver(axes[0, k+1], p, land_mask, vmax_spd, f"{m}\nRMSE={r:.4f}")
    fig.colorbar(im_spd, ax=axes[0, :], location="right",
                 shrink=0.6, label="Speed", pad=0.01)

    plot_path(axes[1, 0], land_mask, path_mask, seed, int(path_mask.sum()))
    im_err = None
    for k, (m, p, r) in enumerate(zip(METHODS, preds, rmses)):
        im_err = plot_error(axes[1, k+1], p, true_np, land_mask, vmax_err,
                             f"Error  (RMSE={r:.4f})")
    fig.colorbar(im_err, ax=axes[1, 1:], location="right",
                 shrink=0.6, label="|error| speed", pad=0.01)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_bar_chart(all_rmse, all_mag, all_angle, all_times, T, stride, n_seeds, out_path):
    methods = list(all_rmse.keys())
    colors  = ["#4C72B0", "#55A868", "#C44E52"]
    x = np.arange(len(methods))
    w = 0.55

    panels = [
        ("Mean Vector RMSE (± 1 std)",   "RMSE",         all_rmse,  "{:.4f}", 0.003),
        ("Mean Magnitude Err (± 1 std)", "|pred|-|true| (m/s)", all_mag,   "{:.4f}", 0.003),
        ("Mean Angle Err (± 1 std)",     "Degrees",      all_angle, "{:.1f}", 0.3),
        ("Mean Inference Time per Seed", "Seconds",      all_times, "{:.1f}s", 0.1),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"T={T} / stride={stride}  —  3 methods, {n_seeds} seeds", fontsize=11)

    for ax, (title, ylabel, data, fmt, pad) in zip(axes, panels):
        means = [np.mean(data[m]) for m in methods]
        stds  = [np.std(data[m])  for m in methods]
        yerr  = stds if title != panels[3][0] else None
        bars  = ax.bar(x, means, w, yerr=yerr, capsize=5, color=colors, alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=8)
        ax.set_ylim(0, max(means) * 1.5)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + pad,
                    fmt.format(val), ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",      required=True)
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--T",           type=int, default=1000)
    p.add_argument("--stride",      type=int, default=10)
    p.add_argument("--n_seeds",     type=int, default=100)
    p.add_argument("--path_steps",  type=int, default=150)
    p.add_argument("--base_ch",     type=int, default=64)
    p.add_argument("--time_dim",    type=int, default=256)
    p.add_argument("--step_size",   type=float, default=0.04)
    p.add_argument("--out_dir",     default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.out_dir is None:
        args.out_dir = os.path.join(script_dir, "results",
                                    f"3methods_100seeds_T{args.T}_s{args.stride}")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"T          : {args.T}  stride={args.stride}  "
          f"({len(range(0, args.T, args.stride))} diffusion steps)")
    print(f"Methods    : {len(METHODS)} ({', '.join(METHODS)})")
    print(f"N seeds    : {args.n_seeds}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Output dir : {args.out_dir}", flush=True)

    test_ds      = OceanCurrentDataset(args.pickle, split=2)
    train_ds     = OceanCurrentDataset(args.pickle, split=0)
    land_mask_np = test_ds.land_mask.numpy()
    ocean_mask   = ~land_mask_np
    n_test       = len(test_ds)

    ckpt      = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch   = ckpt_args.get("base_ch",  args.base_ch)
    time_dim  = ckpt_args.get("time_dim", args.time_dim)
    schedule  = ckpt.get("schedule", "linear")

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    noise_std = ckpt.get("noise_std", None)
    if noise_std is None:
        noise_std = float(train_ds.data[:, :, ~train_ds.land_mask].std())

    diffusion = DDPM(T=args.T, beta_schedule=schedule, device=device, noise_std=noise_std)
    ckpt_name = os.path.basename(args.checkpoint)

    print(f"Loaded     : epoch {ckpt.get('epoch','?')}  "
          f"val_loss={ckpt.get('val_loss', float('nan')):.5f}  "
          f"schedule={schedule}  noise_std={noise_std:.5f}\n", flush=True)

    # 100 non-consecutive seeds spread across the test set (same step=7
    # convention used elsewhere in this folder, e.g. infer_batch_3methods.py)
    seeds   = list(range(0, args.n_seeds * 7, 7))
    n_total = len(seeds)

    all_rmse  = {m: [] for m in METHODS}
    all_mag   = {m: [] for m in METHODS}
    all_angle = {m: [] for m in METHODS}
    all_times = {m: [] for m in METHODS}
    rows = []

    for run_i, seed in enumerate(seeds):
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        print(f"\n[{run_i+1:03d}/{n_total:03d}]  seed={seed}  test_idx={sample_idx}", flush=True)
        row = [seed, sample_idx]
        preds = []

        def run_method(name, fn, **fn_kwargs):
            t0   = time.perf_counter()
            pred = fn(model, diffusion, x0_obs, path_mask, land_mask_np,
                      device=device, stride=args.stride, **fn_kwargs)
            t    = time.perf_counter() - t0
            rmse, mag_rmse, angle_deg = compute_metrics(pred, true_np, ocean_mask)
            all_rmse[name].append(rmse)
            all_mag[name].append(mag_rmse)
            all_angle[name].append(angle_deg)
            all_times[name].append(t)
            print(f"  {name:<20}: RMSE={rmse:.4f}  MagErr={mag_rmse:.4f}  "
                  f"AngleErr={angle_deg:.1f}deg  t={t:.1f}s", flush=True)
            return pred, rmse, mag_rmse, angle_deg, t

        pred, r, m_, a_, t = run_method("MCG z=0.04", mcg_infer, step_size=args.step_size)
        preds.append(pred); row += [r, m_, a_, t]

        pred, r, m_, a_, t = run_method("DPS z=0.04", dps_infer, step_size=args.step_size)
        preds.append(pred); row += [r, m_, a_, t]

        pred, r, m_, a_, t = run_method("DDIM+DPS e1 z=0.04", ddim_dps_infer, eta=1.0, step_size=args.step_size)
        preds.append(pred); row += [r, m_, a_, t]

        rows.append(row)

        if run_i == 0:
            img_path = os.path.join(args.out_dir, f"seed{seed:03d}_comparison.png")
            save_comparison(true_np, preds, land_mask_np, path_mask, seed, sample_idx,
                            [row[2], row[6], row[10]], ckpt_name, args.T, args.stride, img_path)
            print(f"  Saved comparison image -> {img_path}")

    # ── CSV
    csv_path = os.path.join(args.out_dir, "results.csv")
    header = ["seed", "test_idx"]
    for m in METHODS:
        key = m.replace(" ", "_").replace("=", "")
        header += [f"{key}_rmse", f"{key}_mag_rmse", f"{key}_angle_deg", f"{key}_time"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\nCSV saved     : {csv_path}")

    # ── Summary
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"3 Methods  —  T={args.T}  stride={args.stride}\n")
        f.write(f"Checkpoint : {args.checkpoint}\n")
        f.write(f"Schedule   : {schedule}   noise_std={noise_std:.5f}\n")
        f.write(f"N seeds    : {n_total}\n")
        f.write(f"step_size  : {args.step_size}\n")
        f.write("Magnitude error = RMSE of |pred|-|truth| speed (m/s) over ocean cells.\n")
        f.write("Angle error     = mean arccos(pred . truth / (|pred||truth|)) over ocean cells (degrees).\n\n")
        f.write(f"{'Method':<22} {'RMSE':>18} {'MagErr(m/s)':>18} "
                f"{'AngleErr(deg)':>18} {'Time(s)':>10}\n")
        f.write("-" * 90 + "\n")
        for m in METHODS:
            rs = all_rmse[m]; ms = all_mag[m]; ags = all_angle[m]; ts = all_times[m]
            f.write(f"{m:<22} "
                    f"{np.mean(rs):>8.4f}+/-{np.std(rs):<7.4f} "
                    f"{np.mean(ms):>8.4f}+/-{np.std(ms):<7.4f} "
                    f"{np.mean(ags):>8.2f}+/-{np.std(ags):<7.2f} "
                    f"{np.mean(ts):>10.2f}\n")
        f.write("\nPer-seed breakdown:\n")
        hdr = f"  {'Seed':>6}  {'idx':>4}"
        for m in METHODS:
            hdr += f"  {m[:20]:>20}  {'mag':>7}  {'ang':>6}  {'t':>5}"
        f.write(hdr + "\n")
        f.write("-" * (len(hdr) + 2) + "\n")
        for row in rows:
            seed, idx = row[0], row[1]
            line = f"  {seed:6d}  {idx:4d}"
            for k in range(len(METHODS)):
                rmse_v, mag_v, ang_v, time_v = row[2 + k*4: 6 + k*4]
                line += f"  {rmse_v:20.4f}  {mag_v:7.4f}  {ang_v:6.1f}  {time_v:5.1f}"
            f.write(line + "\n")

    print(f"Summary saved : {summary_path}")

    # ── Bar chart
    chart_path = os.path.join(args.out_dir, "bar_chart.png")
    save_bar_chart(all_rmse, all_mag, all_angle, all_times, args.T, args.stride, n_total, chart_path)


if __name__ == "__main__":
    main()
