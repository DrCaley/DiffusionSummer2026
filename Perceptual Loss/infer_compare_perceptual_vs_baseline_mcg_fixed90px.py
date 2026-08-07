"""
infer_compare_perceptual_vs_baseline_mcg_fixed90px.py
========================================================
Same as infer_compare_perceptual_vs_baseline_mcg.py, but the observation path
is generated with a FIXED pixel count (default 90 unique observed cells) for
every seed, instead of a fixed step count.

biased_walk_path(n_steps=N) stops after N steps, but since the walk can
revisit cells, the actual unique pixel count (path_mask.sum()) varies by seed
(we've seen ~121-147 for n_steps=150). biased_walk_path_fixed_pixels instead
walks until exactly `target_pixels` unique cells have been visited, so every
seed gets a directly comparable amount of observed data.

Usage:
    python infer_compare_perceptual_vs_baseline_mcg_fixed90px.py \\
        --pickle /workspace/DiffusionSummer2026/data.pickle \\
        --baseline_checkpoint   "/workspace/DiffusionSummer2026/Repaint vs DPS/best-model-linear-curldiv-gaussian/checkpoints_linear/best_model_linear.pt" \\
        --perceptual_checkpoint "/workspace/DiffusionSummer2026/Perceptual Loss/checkpoints_linear/best_model_linear.pt" \\
        --out_dir "/workspace/DiffusionSummer2026/Perceptual Loss/outputs/perceptual_vs_baseline_mcg_fixed90px_s10_100seeds" \\
        --n_seeds 100 --T 1000 --stride 10 --target_pixels 90 --step_size 0.04
"""

import argparse
import csv
import os
import sys
import time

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

SEEDS = list(range(0, 700, 7))

MODEL_NAMES = ["Linear-Baseline", "Linear-Perceptual"]


# ── fixed-pixel-count observation path ─────────────────────────────────────────

def biased_walk_path_fixed_pixels(
    land_mask:     np.ndarray,
    target_pixels: int = 90,
    seed:          int | None = None,
    straight_bias: float = 0.75,
    max_steps:     int = 20000,
) -> np.ndarray:
    """
    Same directional-persistence random walk as biased_walk_path, but stops
    once exactly `target_pixels` unique cells have been visited, rather than
    after a fixed step count. max_steps is a safety cap in case the walk gets
    trapped in a small pocket before reaching the target (shouldn't happen on
    a well-connected ocean grid, but guards against an infinite loop).
    """
    rng = np.random.default_rng(seed)
    H, W = land_mask.shape

    ocean_cells = list(zip(*np.where(~land_mask)))
    if not ocean_cells:
        raise ValueError("No ocean cells found in land_mask.")
    if target_pixels > len(ocean_cells):
        raise ValueError(f"target_pixels={target_pixels} exceeds total ocean cells={len(ocean_cells)}")

    start = ocean_cells[rng.integers(len(ocean_cells))]
    r, c = int(start[0]), int(start[1])

    path_mask = np.zeros((H, W), dtype=bool)
    path_mask[r, c] = True
    visited_count = 1

    all_dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    cur_dir = all_dirs[rng.integers(4)]

    visit_count = np.zeros((H, W), dtype=np.float32)
    visit_count[r, c] = 1.0

    steps = 0
    while visited_count < target_pixels and steps < max_steps:
        steps += 1
        valid = [
            (dr, dc)
            for dr, dc in all_dirs
            if 0 <= r + dr < H and 0 <= c + dc < W and not land_mask[r + dr, c + dc]
        ]
        if not valid:
            break

        side = (1.0 - straight_bias) / 2.0
        weights = []
        for dr, dc in valid:
            dot = dr * cur_dir[0] + dc * cur_dir[1]
            if dot == 1:
                w = straight_bias
            elif dot == 0:
                w = side
            else:
                w = side * 0.05

            nr, nc = r + dr, c + dc
            novelty = 1.0 / (1.0 + visit_count[nr, nc])
            weights.append(w * novelty)

        weights = np.array(weights, dtype=float)
        weights /= weights.sum()

        idx = rng.choice(len(valid), p=weights)
        dr, dc = valid[idx]
        r, c = r + dr, c + dc
        cur_dir = (dr, dc)
        visit_count[r, c] += 1.0
        if not path_mask[r, c]:
            path_mask[r, c] = True
            visited_count += 1

    if visited_count < target_pixels:
        raise RuntimeError(
            f"Walk trapped after {steps} steps with only {visited_count}/{target_pixels} "
            f"unique cells visited (seed={seed})."
        )

    return path_mask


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


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_errors(pred, truth, ocean_mask, eps=1e-8):
    pu, pv = pred[0][ocean_mask],  pred[1][ocean_mask]
    tu, tv = truth[0][ocean_mask], truth[1][ocean_mask]

    rmse = float(np.sqrt(np.mean((pu - tu)**2 + (pv - tv)**2)))

    pred_mag = np.sqrt(pu**2 + pv**2)
    true_mag = np.sqrt(tu**2 + tv**2)
    mag_err  = float(np.mean(np.abs(pred_mag - true_mag)))

    dot = pu * tu + pv * tv
    cos = np.clip(dot / (pred_mag * true_mag + eps), -1.0, 1.0)
    angle_err_deg = float(np.degrees(np.mean(np.arccos(cos))))

    return rmse, mag_err, angle_err_deg


# ── bar chart ─────────────────────────────────────────────────────────────────

def save_bar_chart(all_rmse, all_mag, all_ang, all_times, T, stride, n_seeds, out_path, step_size, target_pixels):
    keys   = list(all_rmse.keys())
    rmse   = [np.mean(all_rmse[k]) for k in keys]
    rstd   = [np.std(all_rmse[k])  for k in keys]
    mag    = [np.mean(all_mag[k])  for k in keys]
    mstd   = [np.std(all_mag[k])   for k in keys]
    ang    = [np.mean(all_ang[k])  for k in keys]
    astd   = [np.std(all_ang[k])   for k in keys]
    times  = [np.mean(all_times[k]) for k in keys]

    colors = ["#4C72B0", "#C44E52"]
    x = np.arange(len(keys))
    w = 0.5

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.suptitle(f"Linear-Baseline vs Linear-Perceptual  —  MCG z={step_size}  "
                 f"T={T} / stride={stride}  —  {n_seeds} seeds  —  fixed {target_pixels}px path", fontsize=12)

    def _bar(ax, vals, errs, title, ylabel, fmt):
        bars = ax.bar(x, vals, w, yerr=errs, capsize=4, color=colors, alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x); ax.set_xticklabels(keys, fontsize=9)
        ax.set_ylim(0, max(vals) * 1.5 + 1e-9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    fmt.format(val), ha="center", va="bottom", fontsize=8)

    _bar(axes[0], rmse,  rstd, "Mean RMSE (± 1 std)",         "RMSE",   "{:.4f}")
    _bar(axes[1], mag,   mstd, "Mean Magnitude Error (± 1 std)", "|Δ speed|", "{:.4f}")
    _bar(axes[2], ang,   astd, "Mean Angle Error (± 1 std)",  "Degrees","{:.1f}°")
    _bar(axes[3], times, None, "Mean Inference Time / seed",  "Seconds","{:.1f}s")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {out_path}")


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
    p.add_argument("--out_dir",               default="compare_perceptual_vs_baseline_mcg_fixed90px")
    p.add_argument("--n_seeds",               type=int, default=100)
    p.add_argument("--T",                     type=int, default=1000)
    p.add_argument("--stride",                type=int, default=10)
    p.add_argument("--target_pixels",         type=int, default=90)
    p.add_argument("--step_size",             type=float, default=0.04)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    test_ds    = OceanCurrentDataset(args.pickle, split=2)
    land_mask  = test_ds.land_mask.numpy()
    ocean_mask = ~land_mask
    n_test     = len(test_ds)

    baseline_model,   baseline_schedule,   baseline_noise_std   = load_repaint(args.baseline_checkpoint, device)
    perceptual_model, perceptual_schedule, perceptual_noise_std = load_repaint(args.perceptual_checkpoint, device)
    print(f"Linear-Baseline  : schedule={baseline_schedule}  noise_std={baseline_noise_std:.5f}")
    print(f"Linear-Perceptual: schedule={perceptual_schedule}  noise_std={perceptual_noise_std:.5f}")

    baseline_diffusion   = DDPM(T=args.T, beta_schedule=baseline_schedule,
                                 noise_std=baseline_noise_std, device=device,
                                 perceptual_weight=0.0)
    perceptual_diffusion = DDPM(T=args.T, beta_schedule=perceptual_schedule,
                                 noise_std=perceptual_noise_std, device=device,
                                 perceptual_weight=0.0)

    MODELS = {
        "Linear-Baseline":   (baseline_model,   baseline_diffusion),
        "Linear-Perceptual": (perceptual_model, perceptual_diffusion),
    }

    all_rmse  = {k: [] for k in MODEL_NAMES}
    all_mag   = {k: [] for k in MODEL_NAMES}
    all_ang   = {k: [] for k in MODEL_NAMES}
    all_times = {k: [] for k in MODEL_NAMES}
    rows = []

    seeds = SEEDS[:args.n_seeds]
    n_total = len(seeds)
    print(f"Seeds ({n_total}): {seeds}\n", flush=True)

    for run_i, seed in enumerate(seeds):
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path_fixed_pixels(land_mask, target_pixels=args.target_pixels, seed=seed)
        x0_obs     = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        assert path_mask.sum() == args.target_pixels, \
            f"seed={seed}: got {path_mask.sum()} px, expected {args.target_pixels}"

        print(f"[{run_i+1:03d}/{n_total:03d}] seed={seed}  sample={sample_idx}  "
              f"path_cells={int(path_mask.sum())}", flush=True)
        row = [seed, sample_idx]

        for model_name in MODEL_NAMES:
            model, diffusion = MODELS[model_name]

            t0   = time.perf_counter()
            pred = mcg_infer(model, diffusion, x0_obs, path_mask, land_mask,
                              device=device, stride=args.stride, step_size=args.step_size)
            t    = time.perf_counter() - t0
            rmse, mag_err, ang_err = compute_errors(pred, true_np, ocean_mask)

            all_rmse[model_name].append(rmse)
            all_mag[model_name].append(mag_err)
            all_ang[model_name].append(ang_err)
            all_times[model_name].append(t)
            row += [rmse, mag_err, ang_err, t]
            print(f"  {model_name:<18}: rmse={rmse:.4f}  mag_err={mag_err:.4f}  "
                  f"angle_err={ang_err:6.2f}°  t={t:.1f}s", flush=True)

        rows.append(row)

    # ── CSV
    csv_path = os.path.join(args.out_dir, "results.csv")
    header = ["seed", "test_idx"]
    for model_name in MODEL_NAMES:
        key = model_name.replace(" ", "_").replace("-", "_")
        header += [f"{key}_rmse", f"{key}_mag_err", f"{key}_angle_err_deg", f"{key}_time"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # ── Summary
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Linear-Baseline vs Linear-Perceptual  —  MCG z={args.step_size}  "
                f"T={args.T}  stride={args.stride}  fixed path = {args.target_pixels}px\n")
        f.write(f"Baseline   checkpoint : {args.baseline_checkpoint}\n")
        f.write(f"Perceptual checkpoint : {args.perceptual_checkpoint}\n")
        f.write(f"N seeds               : {n_total}\n")
        f.write(f"Target path pixels    : {args.target_pixels}\n\n")
        f.write(f"{'Model':<20} {'Mean RMSE':>10} {'Std RMSE':>9} "
                f"{'Mean MagErr':>12} {'Mean AngErr(deg)':>17} {'Mean Time(s)':>13}\n")
        f.write("-" * 88 + "\n")
        for k in MODEL_NAMES:
            rs, ms, as_, ts = all_rmse[k], all_mag[k], all_ang[k], all_times[k]
            f.write(f"{k:<20} {np.mean(rs):>10.4f} {np.std(rs):>9.4f} "
                    f"{np.mean(ms):>12.4f} {np.mean(as_):>17.2f} {np.mean(ts):>13.2f}\n")

    print(f"\nCSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")

    # ── Bar chart
    chart_path = os.path.join(args.out_dir, "bar_chart.png")
    save_bar_chart(all_rmse, all_mag, all_ang, all_times, args.T, args.stride,
                    n_total, chart_path, step_size=args.step_size, target_pixels=args.target_pixels)

    print("\nDone.")


if __name__ == "__main__":
    main()
