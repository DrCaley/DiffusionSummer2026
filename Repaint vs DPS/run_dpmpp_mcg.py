"""
run_dpmpp_mcg.py
=================
DPM-Solver++(2M) (Lu et al. 2022) as the reverse-step integrator, combined
with MCG's guidance (Chung et al. 2022: DPS gradient correction + hard
re-noised merge of the known path cells) — replacing the ancestral
`p_sample_step` backbone that `mcg_infer` (run_new_inverse_methods.py) uses
with a 2nd-order multistep ODE solver in data-prediction (x0_hat) form.

Design (see the "would dpm replace mcg" discussion this follows up on):
DPM-Solver++'s speed comes from a multistep extrapolation term that assumes
the trajectory of x0_hat across steps is smooth. To avoid feeding a
guidance-perturbed quantity into that extrapolation (which risks destabilizing
it), the multistep memory (`prev_x0`) always carries the RAW model x0_hat —
untouched by guidance. The MCG gradient correction is applied only as an
additive perturbation to this step's *output*, exactly where it's applied in
the ancestral mcg_infer, so guidance and integrator remain decoupled:

  1. x0_hat = Tweedie(xt, eps_hat)                         (raw model output)
  2. grad   = d/dxt of ||mask*(x0_hat - x0_known)||^2       (MCG gradient, as before)
  3. xt_next = DPM-Solver++(2M) step using x0_hat (+ prev_x0 for 2nd order)
  4. xt_next = xt_next - step_size/||grad|| * grad          (MCG correction)
  5. xt_next = hard-merge known cells with re-noised x0_known (MCG/RePaint merge)
  6. carry (x0_hat, log-SNR) forward as (prev_x0, prev_lam) for the next step

Usage:
    python3 run_dpmpp_mcg.py --pickle data.pickle --checkpoint ckpt.pt \\
        --T 1000 --stride 10 --n_seeds 200 --mcg_step 0.04 \\
        --out_dir results/dpmpp_mcg_200samples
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

# 200 distinct samples (all < the ~1965-sample test set, no wraparound reuse
# of ground-truth fields — unlike the earlier 100-seed x2 repeatability runs,
# which intentionally reused the same 100 seeds to test run-to-run noise).
SEEDS = list(range(0, 1400, 7))   # 200 seeds: 0, 7, 14, ..., 1393


def dpmpp_mcg_infer(model, diffusion, x0_known, path_mask, land_mask,
                    device="cpu", stride=1, step_size=0.04):
    H, W       = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t    = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t     = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t    = 1.0 - land_t

    ab    = diffusion.alpha_bar                      # (T,)
    alpha = ab.sqrt()
    sigma = diffusion.noise_std * (1.0 - ab).sqrt()
    lamb  = torch.log(alpha) - torch.log(sigma.clamp(min=1e-20))

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    prev_x0, prev_lam = None, None

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        xt_in = xt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        pred_noise = model(xt_in, t_vec)
        ab_t = diffusion.alpha_bar[t_int]
        x0_hat = (xt_in - (1.0 - ab_t).sqrt() * pred_noise) / ab_t.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        residual = known_t * (x0_hat - x0_known_t)
        norm_sq  = (residual ** 2).sum()
        grad     = torch.autograd.grad(norm_sq, xt_in)[0]

        with torch.no_grad():
            x0_hat_d = x0_hat.detach()

            if t_prev_int == 0:
                # Final step: DPM-Solver++'s closed-form linear part is
                # singular at sigma->0 (log-SNR -> +inf); every other method
                # in this project special-cases t=0 the same way.
                xt_unknown = x0_hat_d
            else:
                lam_s, lam_t = lamb[t_int], lamb[t_prev_int]
                h = lam_t - lam_s
                sig_ratio = sigma[t_prev_int] / sigma[t_int]
                a_t = alpha[t_prev_int]
                phi = torch.expm1(-h)

                if prev_x0 is None:
                    D = x0_hat_d                       # 1st-order (DDIM) bootstrap
                else:
                    r = (lam_s - prev_lam) / h
                    D = (1.0 + 0.5 / r) * x0_hat_d - (0.5 / r) * prev_x0

                xt_unknown = sig_ratio * xt_in.detach() - a_t * phi * D

            norm = norm_sq.sqrt().item() + 1e-8
            xt_unknown = xt_unknown - (step_size / norm) * grad.detach()

            t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
            xt_known_noisy, _ = diffusion.q_sample(x0_known_t, t_prev_t)
            xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
            xt = xt * ocean_t

            if t_prev_int != 0:
                prev_x0, prev_lam = x0_hat_d, lamb[t_int]

    return xt.squeeze(0).cpu().numpy()


def save_bar_chart(all_rmse, all_times, T, stride, n_seeds, out_path):
    methods = list(all_rmse.keys())
    rmse    = [np.mean(all_rmse[m]) for m in methods]
    std     = [np.std(all_rmse[m])  for m in methods]
    times   = [np.mean(all_times[m]) for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(8, 6))
    fig.suptitle(f"T={T} / stride={stride}  —  {n_seeds} samples", fontsize=11)

    ax = axes[0]
    bars = ax.bar(methods, rmse, 0.5, yerr=std, capsize=5, color="#8172B2", alpha=0.85)
    ax.set_title("Mean RMSE (± 1 std)", fontsize=10)
    ax.set_ylabel("RMSE")
    ax.set_ylim(0, max(rmse) * 1.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
    for bar, val in zip(bars, rmse):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    bars = ax.bar(methods, times, 0.5, color="#8172B2", alpha=0.85)
    ax.set_title("Mean Inference Time per Sample (s)", fontsize=10)
    ax.set_ylabel("Seconds")
    ax.set_ylim(0, max(times) * 1.35)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{val:.2f}s", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",     required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T",          type=int, default=1000)
    p.add_argument("--stride",     type=int, default=10)
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--base_ch",    type=int, default=64)
    p.add_argument("--time_dim",   type=int, default=256)
    p.add_argument("--n_seeds",    type=int, default=200)
    p.add_argument("--mcg_step",   type=float, default=0.04)
    p.add_argument("--out_dir",    default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.out_dir is None:
        args.out_dir = os.path.join(script_dir, "results",
                                    f"dpmpp_mcg_T{args.T}_s{args.stride}_{args.n_seeds}samples")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"T          : {args.T}  stride={args.stride}  "
          f"({len(range(0, args.T, args.stride))} diffusion steps)")
    print(f"Method     : DPM-Solver++(2M) + MCG z={args.mcg_step}")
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

    print(f"Loaded     : epoch {ckpt.get('epoch','?')}  schedule={schedule}  "
          f"noise_std={noise_std:.5f}\n", flush=True)

    seeds   = SEEDS[:args.n_seeds]
    n_total = len(seeds)

    rmses, times, rows = [], [], []
    for run_i, seed in enumerate(seeds):
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        t0 = time.perf_counter()
        pred = dpmpp_mcg_infer(model, diffusion, x0_obs, path_mask, land_mask_np,
                               device=device, stride=args.stride, step_size=args.mcg_step)
        elapsed = time.perf_counter() - t0

        rmse = float(np.sqrt(np.mean((pred[:, ocean_mask] - true_np[:, ocean_mask])**2)))
        rmses.append(rmse); times.append(elapsed)
        rows.append((seed, sample_idx, rmse, elapsed))
        print(f"[{run_i+1:03d}/{n_total:03d}]  seed={seed:4d}  RMSE={rmse:.4f}  t={elapsed:.1f}s", flush=True)

    mean_rmse, std_rmse, mean_time = float(np.mean(rmses)), float(np.std(rmses)), float(np.mean(times))

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "test_idx", "dpmpp_mcg_rmse", "dpmpp_mcg_time"])
        w.writerows(rows)

    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"DPM-Solver++(2M) + MCG z={args.mcg_step}  —  T={args.T}  stride={args.stride}\n")
        f.write(f"Checkpoint : {args.checkpoint}\n")
        f.write(f"N samples  : {n_total}\n\n")
        f.write(f"Mean RMSE  : {mean_rmse:.4f}   Std: {std_rmse:.4f}\n")
        f.write(f"Min/Max    : {min(rmses):.4f} / {max(rmses):.4f}\n")
        f.write(f"Mean Time  : {mean_time:.2f}s\n\n")
        f.write(f"{'Seed':>6}  {'idx':>5}  {'RMSE':>9}  {'Time(s)':>9}\n")
        f.write("-" * 40 + "\n")
        for seed, idx, rmse, t in rows:
            f.write(f"{seed:6d}  {idx:5d}  {rmse:9.4f}  {t:9.2f}\n")

    print(f"\nMean RMSE: {mean_rmse:.4f}  Std: {std_rmse:.4f}  Mean time: {mean_time:.2f}s")
    print(f"CSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")

    chart_path = os.path.join(args.out_dir, "bar_chart.png")
    save_bar_chart({"DPM++ + MCG": rmses}, {"DPM++ + MCG": times}, args.T, args.stride, n_total, chart_path)


if __name__ == "__main__":
    main()
