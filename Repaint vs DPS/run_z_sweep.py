"""
run_z_sweep.py
=================================
Cheap step-size (z / zeta) sweep for MCG and DPS.

For a small subset of seeds (default: first 10 of the standard
range(0, 700, 7) set), runs MCG and DPS at each of several z values and
reports mean RMSE per (method, z). Uses the same noise draw across z values
within a seed (common random numbers) so differences are attributable to z,
not to sampling stochasticity.

Usage:
    python3 run_z_sweep.py --pickle data.pickle --checkpoint ckpt.pt \\
        --T 1000 --stride 10 --n_seeds 10 --z_values 0.01 0.02 0.04 0.06 0.08 \\
        --out_dir results/z_sweep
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
import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint
from repaint_infer import biased_walk_path

SEEDS = list(range(0, 700, 7))   # standard 100-seed set; we use a prefix


# ── MCG (DPS gradient + hard re-noised merge, r=1) ─────────────────────────────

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


# ── DPS ─────────────────────────────────────────────────────────────────────

def dps_infer(model, diffusion, x0_known, path_mask, land_mask,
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
        ab     = diffusion.alpha_bar[t_int]
        x0_hat = (xt_in - (1.0 - ab).sqrt() * pred_noise) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        residual = known_t * (x0_hat - x0_known_t)
        norm_sq  = (residual ** 2).sum()
        grad     = torch.autograd.grad(norm_sq, xt_in)[0]

        with torch.no_grad():
            xt_next = diffusion.p_sample_step(model, xt_in.detach(), t_int, t_prev_int)
            norm    = norm_sq.sqrt().item() + 1e-8
            xt_next = xt_next - (step_size / norm) * grad.detach()
            xt      = xt_next * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ── Plot ─────────────────────────────────────────────────────────────────

def save_sweep_plot(z_values, mcg_means, mcg_stds, dps_means, dps_stds, n_seeds, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(z_values, mcg_means, yerr=mcg_stds, marker="o", capsize=4,
                color="#4C72B0", label="MCG")
    ax.errorbar(z_values, dps_means, yerr=dps_stds, marker="s", capsize=4,
                color="#C44E52", label="DPS")
    ax.set_xlabel("z (step size)")
    ax.set_ylabel("Mean RMSE")
    ax.set_title(f"z sweep — {n_seeds} seeds")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved: {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",     required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T",          type=int, default=1000)
    p.add_argument("--stride",     type=int, default=10)
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--base_ch",    type=int, default=64)
    p.add_argument("--time_dim",   type=int, default=256)
    p.add_argument("--n_seeds",    type=int, default=10)
    p.add_argument("--z_values",   type=float, nargs="+",
                   default=[0.01, 0.02, 0.04, 0.06, 0.08])
    p.add_argument("--out_dir",    default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.out_dir is None:
        args.out_dir = os.path.join(script_dir, "results", "z_sweep")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"T          : {args.T}  stride={args.stride}  "
          f"({len(range(0, args.T, args.stride))} diffusion steps)")
    print(f"N seeds    : {args.n_seeds}")
    print(f"z values   : {args.z_values}")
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

    print(f"Loaded     : epoch {ckpt.get('epoch','?')}  "
          f"val_loss={ckpt.get('val_loss', float('nan')):.5f}  "
          f"schedule={schedule}  noise_std={noise_std:.5f}\n", flush=True)

    seeds = SEEDS[:args.n_seeds]

    rows = []
    mcg_rmse = {z: [] for z in args.z_values}
    dps_rmse = {z: [] for z in args.z_values}

    for run_i, seed in enumerate(seeds):
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        for z in args.z_values:
            print(f"[{run_i+1:02d}/{len(seeds):02d}]  seed={seed}  z={z}", flush=True)

            torch.manual_seed(seed)   # common random numbers across z, per method
            t0 = time.perf_counter()
            mcg_pred = mcg_infer(model, diffusion, x0_obs, path_mask, land_mask_np,
                                  device=device, stride=args.stride, step_size=z)
            t_mcg = time.perf_counter() - t0
            r_mcg = float(np.sqrt(np.mean(
                (mcg_pred[:, ocean_mask] - true_np[:, ocean_mask])**2)))

            torch.manual_seed(seed)   # same draw as the MCG call above
            t0 = time.perf_counter()
            dps_pred = dps_infer(model, diffusion, x0_obs, path_mask, land_mask_np,
                                  device=device, stride=args.stride, step_size=z)
            t_dps = time.perf_counter() - t0
            r_dps = float(np.sqrt(np.mean(
                (dps_pred[:, ocean_mask] - true_np[:, ocean_mask])**2)))

            print(f"    MCG RMSE={r_mcg:.4f} t={t_mcg:.1f}s   DPS RMSE={r_dps:.4f} t={t_dps:.1f}s",
                  flush=True)

            mcg_rmse[z].append(r_mcg)
            dps_rmse[z].append(r_dps)
            rows.append([seed, z, r_mcg, t_mcg, r_dps, t_dps])

    # ── CSV
    csv_path = os.path.join(args.out_dir, "z_sweep.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "z", "mcg_rmse", "mcg_time", "dps_rmse", "dps_time"])
        w.writerows(rows)

    # ── Summary
    summary_path = os.path.join(args.out_dir, "z_sweep_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"z sweep  —  T={args.T}  stride={args.stride}  n_seeds={len(seeds)}\n")
        f.write(f"Checkpoint : {args.checkpoint}\n")
        f.write(f"Schedule   : {schedule}   noise_std={noise_std:.5f}\n\n")
        f.write(f"{'z':>6}  {'MCG mean RMSE':>14}  {'MCG std':>8}  "
                f"{'DPS mean RMSE':>14}  {'DPS std':>8}\n")
        f.write("-" * 62 + "\n")
        for z in args.z_values:
            f.write(f"{z:>6.3f}  {np.mean(mcg_rmse[z]):>14.4f}  {np.std(mcg_rmse[z]):>8.4f}  "
                     f"{np.mean(dps_rmse[z]):>14.4f}  {np.std(dps_rmse[z]):>8.4f}\n")

    print(f"\nCSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")

    mcg_means = [np.mean(mcg_rmse[z]) for z in args.z_values]
    mcg_stds  = [np.std(mcg_rmse[z])  for z in args.z_values]
    dps_means = [np.mean(dps_rmse[z]) for z in args.z_values]
    dps_stds  = [np.std(dps_rmse[z])  for z in args.z_values]

    plot_path = os.path.join(args.out_dir, "z_sweep_plot.png")
    save_sweep_plot(args.z_values, mcg_means, mcg_stds, dps_means, dps_stds, len(seeds), plot_path)


if __name__ == "__main__":
    main()
