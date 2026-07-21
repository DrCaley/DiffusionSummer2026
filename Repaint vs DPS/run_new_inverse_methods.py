"""
run_new_inverse_methods.py
===========================
Benchmarks five posterior-sampling / guidance algorithms for the sparse-path
ocean-current inpainting problem, adapted to this problem's forward operator:
A = a diagonal 0/1 observation mask (an orthogonal projection, so its
pseudoinverse is itself, A+ = A^T = A). That structure lets several of these
papers' general formulas collapse to simple closed forms below.

  1. DDNM  — Wang, Yu & Zhang, "Zero-Shot Image Restoration Using Denoising
             Diffusion Null-Space Models" (ICLR 2023). Every step, x0_hat is
             hard-projected so the known path cells exactly equal the
             observation (range-space term) while the model fills the rest
             (null-space term) — no gradient, no step-size to tune.
  2. PiGDM — Song, Vahdat, Mardani & Kautz, "Pseudoinverse-Guided Diffusion
             Models for Inverse Problems" (ICLR 2023). Blends x0_hat toward
             the observation with a weight r_t^2/(r_t^2+sigma_y^2) that
             anneals automatically from mostly-model (large t, noisy xt) to
             mostly-data (small t) — replacing DPS's hand-tuned step size
             with a principled, schedule-derived one.
  3. DiffPIR — Zhu, Zhang, Van Gool & Timofte, "Denoising Diffusion Models
             for Plug-and-Play Image Restoration" (CVPR-W 2023). Same hard
             data-consistency projection as DDNM, but the reverse step
             blends the deterministic epsilon-direction with fresh noise via
             a tunable stochasticity parameter zeta (zeta=1 -> ancestral,
             zeta=0 -> DDIM-like).
  4. CoPaint — Zhang et al., "Towards Coherent Image Inpainting Using
             Denoising Diffusion Implicit Models" (ICML 2023). DDIM
             backbone (eta=0); at each step, a short inner Adam loop refines
             xt against the masked reconstruction loss *before* the DDIM
             update, in place of RePaint's stochastic resample loop.
  5. MCG   — Chung, Kim, Kim & Ye, "Improving Diffusion Models for Inverse
             Problems Using Manifold Constraints" (NeurIPS 2022). A DPS
             gradient correction followed by a hard projection of the known
             region onto the (re-noised) observation, r=1 (no resampling).
             For this diagonal-mask operator this is algebraically the same
             family as this folder's existing "RD r=1" hybrid; it is
             reimplemented here under its original name for a like-for-like
             comparison against the four methods above.

All five share the biased-walk sparse observation mask, the pretrained
Repaint UNet checkpoint, and the RMSE-on-ocean-cells scoring used by
compare_methods.py / run_12methods.py, so results are directly comparable.

Usage:
    python run_new_inverse_methods.py --pickle data.pickle \\
        --checkpoint best_model_linear.pt --T 1000 --stride 10 --n_seeds 20 \\
        --out_dir results/new_methods_T1000_s10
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

# 20 non-consecutive seeds spread across the test set (same list used by
# compare_methods.py) so results line up with the earlier method comparisons.
SEEDS = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63,
         70, 77, 84, 91, 98, 105, 112, 119, 126, 133]

METHODS = ["DDNM", "PiGDM", "DiffPIR", "CoPaint", "MCG"]


# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────────

def _masks(x0_known, path_mask, land_mask, device):
    H, W = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t  = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t = 1.0 - land_t
    return H, W, x0_known_t, known_t, ocean_t


def _ancestral_step(diffusion, x0_pred, xt, t_int, t_prev_int, device):
    """Standard DDPM posterior q(x_{t-1}|x_t,x0) mean/variance for a strided
    jump t_int -> t_prev_int, given an (already corrected) x0 estimate.
    Mirrors diffusion.p_sample_step's math but takes x0_pred directly so a
    guidance correction can be applied to it first."""
    ab      = diffusion.alpha_bar[t_int]
    ab_prev = diffusion.alpha_bar[t_prev_int] if t_prev_int > 0 else torch.tensor(1.0, device=device)
    alpha_eff = ab / ab_prev
    beta_eff  = 1.0 - alpha_eff

    coef1 = ab_prev.sqrt() * beta_eff / (1.0 - ab)
    coef2 = alpha_eff.sqrt() * (1.0 - ab_prev) / (1.0 - ab)
    mean  = coef1 * x0_pred + coef2 * xt

    var = (1.0 - ab_prev) / (1.0 - ab) * beta_eff
    return mean + var.sqrt() * torch.randn_like(xt) * diffusion.noise_std


# ──────────────────────────────────────────────────────────────────────────────
# 1. DDNM — hard null-space data consistency, no hyperparameters
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def ddnm_infer(model, diffusion, x0_known, path_mask, land_mask,
               device="cpu", stride=1):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        pred_noise = model(xt, t_vec)
        ab = diffusion.alpha_bar[t_int]
        x0_hat = (xt - (1.0 - ab).sqrt() * pred_noise) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        # Null-space correction: A+ y + (I - A+A) x0_hat, for A = diagonal mask
        # this is simply "known cells <- y, unknown cells <- x0_hat".
        x0_hat = known_t * x0_known_t + (1.0 - known_t) * x0_hat

        if t_int == 0:
            xt = x0_hat * ocean_t
            break

        xt = _ancestral_step(diffusion, x0_hat, xt, t_int, t_prev_int, device)
        xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# 2. PiGDM — variance-annealed soft guidance toward the observation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def pigdm_infer(model, diffusion, x0_known, path_mask, land_mask,
                device="cpu", stride=1, sigma_y=0.05):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))
    sigma_y2 = sigma_y ** 2

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        pred_noise = model(xt, t_vec)
        ab = diffusion.alpha_bar[t_int]
        x0_hat = (xt - (1.0 - ab).sqrt() * pred_noise) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        # r_t^2 = Var[x0 | xt] under the forward marginal (Tweedie), the
        # pseudoinverse-guidance weight anneals with it: w -> 1 as t -> T
        # (trust the observation more once the model's own estimate is
        # noisy), w -> 0 as t -> 0.
        r_t2 = (1.0 - ab) / ab
        w = r_t2 / (r_t2 + sigma_y2)
        x0_hat = x0_hat + w * known_t * (x0_known_t - x0_hat)

        if t_int == 0:
            xt = x0_hat * ocean_t
            break

        xt = _ancestral_step(diffusion, x0_hat, xt, t_int, t_prev_int, device)
        xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# 3. DiffPIR — hard data consistency + tunable stochasticity (zeta)
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def diffpir_infer(model, diffusion, x0_known, path_mask, land_mask,
                   device="cpu", stride=1, zeta=1.0):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        eps_hat = model(xt, t_vec)
        ab      = diffusion.alpha_bar[t_int]
        ab_prev = diffusion.alpha_bar[t_prev_int] if t_prev_int > 0 else torch.tensor(1.0, device=device)

        x0_hat = (xt - (1.0 - ab).sqrt() * eps_hat) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        # HQS proximal / data-consistency step: for a noiseless diagonal mask
        # this closed-form reduces to a hard replacement of the known cells.
        x0_hat = known_t * x0_known_t + (1.0 - known_t) * x0_hat

        if t_int == 0:
            xt = x0_hat * ocean_t
            break

        noise = torch.randn_like(xt) * diffusion.noise_std
        x_unknown = (ab_prev.sqrt() * x0_hat
                     + (1.0 - ab_prev).sqrt() * ((1.0 - zeta) ** 0.5 * eps_hat
                                                  + zeta ** 0.5 * noise))
        xt = x_unknown * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# 4. CoPaint — DDIM backbone + short Adam refinement loop per step
# ──────────────────────────────────────────────────────────────────────────────

def copaint_infer(model, diffusion, x0_known, path_mask, land_mask,
                   device="cpu", stride=1, n_opt_steps=3, opt_lr=0.02):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)
        ab = diffusion.alpha_bar[t_int]

        # ── Inner coherence loop: refine xt to satisfy the masked
        # reconstruction objective before taking the DDIM step (CoPaint's
        # substitute for RePaint's stochastic resampling loop).
        xt_var = xt.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([xt_var], lr=opt_lr)
        for _ in range(n_opt_steps):
            opt.zero_grad()
            eps_hat = model(xt_var, t_vec)
            x0_hat = (xt_var - (1.0 - ab).sqrt() * eps_hat) / ab.sqrt()
            x0_hat = x0_hat.clamp(-1.5, 1.5)
            loss = (known_t * (x0_hat - x0_known_t)).pow(2).sum()
            loss.backward()
            opt.step()
        xt = xt_var.detach()

        with torch.no_grad():
            eps_hat = model(xt, t_vec)
            x0_hat = (xt - (1.0 - ab).sqrt() * eps_hat) / ab.sqrt()
            x0_hat = x0_hat.clamp(-1.5, 1.5)

            t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
            xt_known_noisy, _ = diffusion.q_sample(x0_known_t, t_prev_t)

            if t_int == 0:
                xt = known_t * xt_known_noisy + (1.0 - known_t) * x0_hat
                xt = xt * ocean_t
                break

            ab_prev = diffusion.alpha_bar[t_prev_int] if t_prev_int > 0 else torch.tensor(1.0, device=device)
            # eta = 0 (deterministic DDIM step)
            x_unknown = ab_prev.sqrt() * x0_hat + (1.0 - ab_prev).sqrt() * eps_hat

            xt = known_t * xt_known_noisy + (1.0 - known_t) * x_unknown
            xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# 5. MCG — DPS gradient correction + hard re-noised merge, r=1 (no resampling)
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

            # Manifold-constraint projection: hard-replace the known region
            # with the re-noised observation (no resampling loop, r=1).
            t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
            xt_known_noisy, _ = diffusion.q_sample(x0_known_t, t_prev_t)
            xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
            xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# Bar chart
# ──────────────────────────────────────────────────────────────────────────────

def save_bar_chart(all_rmse, all_times, T, stride, n_seeds, out_path):
    methods = list(all_rmse.keys())
    rmse    = [np.mean(all_rmse[m]) for m in methods]
    std     = [np.std(all_rmse[m])  for m in methods]
    times   = [np.mean(all_times[m]) for m in methods]

    colors = ["#4C72B0", "#55A868", "#C44E52", "#E08B3A", "#8172B2"]
    x = np.arange(len(methods))
    w = 0.55

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(f"T={T} / stride={stride}  —  5 New Methods, {n_seeds} seeds", fontsize=11)

    ax = axes[0]
    bars = ax.bar(x, rmse, w, yerr=std, capsize=5, color=colors, alpha=0.85)
    ax.set_title("Mean RMSE (± 1 std)", fontsize=10)
    ax.set_ylabel("RMSE")
    ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylim(0, max(rmse) * 1.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
    for bar, val in zip(bars, rmse):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    ax = axes[1]
    bars = ax.bar(x, times, w, color=colors, alpha=0.85)
    ax.set_title("Mean Inference Time per Seed (s)", fontsize=10)
    ax.set_ylabel("Seconds")
    ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylim(0, max(times) * 1.35)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{val:.1f}s", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",     required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T",          type=int, default=1000)
    p.add_argument("--stride",     type=int, default=None)
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--base_ch",    type=int, default=64)
    p.add_argument("--time_dim",   type=int, default=256)
    p.add_argument("--n_seeds",    type=int, default=None)
    p.add_argument("--out_dir",    default=None)
    p.add_argument("--pigdm_sigma_y",   type=float, default=0.05)
    p.add_argument("--diffpir_zeta",    type=float, default=1.0)
    p.add_argument("--copaint_opt_steps", type=int,   default=3)
    p.add_argument("--copaint_opt_lr",    type=float, default=0.02)
    p.add_argument("--mcg_step_size",     type=float, default=0.04)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stride = args.stride if args.stride is not None else max(1, args.T // 100)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.out_dir is None:
        args.out_dir = os.path.join(script_dir, "results", f"new_methods_T{args.T}_s{stride}")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"T          : {args.T}  stride={stride}  "
          f"({len(range(0, args.T, stride))} diffusion steps)")
    print(f"Methods    : {len(METHODS)} ({', '.join(METHODS)})")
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

    seeds   = SEEDS[:args.n_seeds] if args.n_seeds is not None else SEEDS
    n_total = len(seeds)

    all_rmse  = {m: [] for m in METHODS}
    all_times = {m: [] for m in METHODS}
    rows = []

    for run_i, seed in enumerate(seeds):
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        print(f"\n[{run_i+1:02d}/{n_total:02d}]  seed={seed}  test_idx={sample_idx}", flush=True)
        row = [seed, sample_idx]

        def run_method(name, fn, *fn_args, **fn_kwargs):
            t0   = time.perf_counter()
            pred = fn(*fn_args, **fn_kwargs)
            t    = time.perf_counter() - t0
            rmse = float(np.sqrt(np.mean(
                (pred[:, ocean_mask] - true_np[:, ocean_mask]) ** 2)))
            all_rmse[name].append(rmse)
            all_times[name].append(t)
            print(f"  {name:<10}: RMSE={rmse:.4f}  t={t:.1f}s", flush=True)
            return rmse, t

        r, t = run_method("DDNM", ddnm_infer, model, diffusion, x0_obs, path_mask, land_mask_np,
                           device=device, stride=stride)
        row += [r, t]
        r, t = run_method("PiGDM", pigdm_infer, model, diffusion, x0_obs, path_mask, land_mask_np,
                           device=device, stride=stride, sigma_y=args.pigdm_sigma_y)
        row += [r, t]
        r, t = run_method("DiffPIR", diffpir_infer, model, diffusion, x0_obs, path_mask, land_mask_np,
                           device=device, stride=stride, zeta=args.diffpir_zeta)
        row += [r, t]
        r, t = run_method("CoPaint", copaint_infer, model, diffusion, x0_obs, path_mask, land_mask_np,
                           device=device, stride=stride, n_opt_steps=args.copaint_opt_steps,
                           opt_lr=args.copaint_opt_lr)
        row += [r, t]
        r, t = run_method("MCG", mcg_infer, model, diffusion, x0_obs, path_mask, land_mask_np,
                           device=device, stride=stride, step_size=args.mcg_step_size)
        row += [r, t]

        rows.append(row)

    # ── CSV
    csv_path = os.path.join(args.out_dir, "results.csv")
    header = ["seed", "test_idx"]
    for m in METHODS:
        header += [f"{m}_rmse", f"{m}_time"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # ── Summary
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"5 New Inverse-Problem Methods  —  T={args.T}  stride={stride}\n")
        f.write(f"Checkpoint : {args.checkpoint}\n")
        f.write(f"Schedule   : {schedule}   noise_std={noise_std:.5f}\n")
        f.write(f"N seeds    : {n_total}\n")
        f.write(f"Hyperparams: pigdm_sigma_y={args.pigdm_sigma_y}  diffpir_zeta={args.diffpir_zeta}  "
                f"copaint_opt_steps={args.copaint_opt_steps}  copaint_opt_lr={args.copaint_opt_lr}  "
                f"mcg_step_size={args.mcg_step_size}\n\n")
        f.write(f"{'Method':<10} {'Mean RMSE':>10} {'Std RMSE':>10} "
                f"{'Min':>8} {'Max':>8} {'Mean Time(s)':>13}\n")
        f.write("-" * 65 + "\n")
        for m in METHODS:
            rs = all_rmse[m]; ts = all_times[m]
            f.write(f"{m:<10} {np.mean(rs):>10.4f} {np.std(rs):>10.4f} "
                    f"{np.min(rs):>8.4f} {np.max(rs):>8.4f} {np.mean(ts):>13.2f}\n")
        f.write("\nPer-seed breakdown:\n")
        hdr = f"  {'Seed':>6}  {'idx':>4}"
        for m in METHODS:
            hdr += f"  {m[:10]:>10}  {'t':>5}"
        f.write(hdr + "\n")
        f.write("-" * (len(hdr) + 2) + "\n")
        for row in rows:
            seed, idx = row[0], row[1]
            line = f"  {seed:6d}  {idx:4d}"
            for k in range(len(METHODS)):
                rmse_v = row[2 + k*2]
                time_v = row[3 + k*2]
                line += f"  {rmse_v:10.4f}  {time_v:5.1f}"
            f.write(line + "\n")

    print(f"\nCSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")

    # ── Bar chart
    chart_path = os.path.join(args.out_dir, "bar_chart.png")
    save_bar_chart(all_rmse, all_times, args.T, stride, n_total, chart_path)


if __name__ == "__main__":
    main()
