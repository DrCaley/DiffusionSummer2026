"""
infer_autoencoder_vs_baseline.py
===================================
Compares the ORIGINAL inpainting autoencoder (Autoencoder Cascade/
best_model_autoencoder.pt — trained directly on sparse observation masks,
mask_ratio 1-6%, the matching regime for a real robot-path observation) used
standalone, via a single forward pass (no diffusion sampling at all), against
the diffusion model + RePaint r=10 (Linear-Baseline).

This is NOT the same autoencoder as the perceptual-loss encoders used
elsewhere in this folder (those were fine-tuned toward 80-100% observation,
which would be a mismatched regime for genuine sparse inference) — this uses
the untouched original checkpoint, for its original intended purpose.

Same paired-seed setup as the other comparison scripts: for N seeds using
biased_walk_path, each seed's sample index and path mask are shared across
both methods. Reports RMSE, magnitude error, angle error, and inference time.

Usage:
    python infer_autoencoder_vs_baseline.py \\
        --pickle /workspace/DiffusionSummer2026/data.pickle \\
        --baseline_checkpoint "/workspace/DiffusionSummer2026/Repaint vs DPS/best-model-linear-curldiv-gaussian/checkpoints_linear/best_model_linear.pt" \\
        --ae_checkpoint "/workspace/DiffusionSummer2026/Autoencoder Cascade/best_model_autoencoder.pt" \\
        --out_dir "/workspace/DiffusionSummer2026/Perceptual Loss/outputs/ae_only_vs_baseline_r10_s10_20seeds" \\
        --n_seeds 20 --T 1000 --stride 10 --path_steps 150 --r 10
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
from repaint_infer import biased_walk_path
from ae_model      import RepaintAutoencoder

SEEDS = list(range(0, 700, 7))

MODEL_NAMES = ["Linear-Baseline", "Autoencoder-Only"]


# ── inference: RePaint r=N (diffusion) ─────────────────────────────────────────

@torch.no_grad()
def repaint_infer(model, diffusion, x0_known, path_mask, land_mask,
                   r=1, device="cpu", stride=1):
    H, W     = x0_known.shape[1:]
    x0_known = x0_known.unsqueeze(0).to(device)
    known_t  = torch.from_numpy(path_mask).float().to(device)[None, None]
    ocean_t  = 1.0 - torch.from_numpy(land_mask).float().to(device)[None, None]

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0
        for j in range(r):
            xt_unk = diffusion.p_sample_step(model, xt, t_int, t_prev_int)
            t_prev = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
            xt_kn, _ = diffusion.q_sample(x0_known, t_prev)
            xt = (known_t * xt_kn + (1 - known_t) * xt_unk) * ocean_t
            if j < r - 1 and t_int > 0:
                xt = diffusion.q_sample_from_prev(xt, t_int, t_prev_int) * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ── inference: autoencoder only (single forward pass, no diffusion) ───────────

@torch.no_grad()
def ae_infer(model, x0_known, path_mask, land_mask, device="cpu"):
    obs = torch.from_numpy(path_mask).float().to(device)[None, None]  # (1,1,H,W)
    x0_known = x0_known.unsqueeze(0).to(device)                        # (1,2,H,W)
    x_masked = x0_known * obs
    inp = torch.cat([x_masked, obs], dim=1)                            # (1,3,H,W)
    pred = model(inp)
    ocean_t = 1.0 - torch.from_numpy(land_mask).float().to(device)[None, None]
    pred = pred * ocean_t
    return pred.squeeze(0).cpu().numpy()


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

def save_bar_chart(all_rmse, all_mag, all_ang, all_times, T, stride, n_seeds, out_path, r):
    keys   = list(all_rmse.keys())
    rmse   = [np.mean(all_rmse[k]) for k in keys]
    rstd   = [np.std(all_rmse[k])  for k in keys]
    mag    = [np.mean(all_mag[k])  for k in keys]
    mstd   = [np.std(all_mag[k])   for k in keys]
    ang    = [np.mean(all_ang[k])  for k in keys]
    astd   = [np.std(all_ang[k])   for k in keys]
    times  = [np.mean(all_times[k]) for k in keys]

    colors = ["#4C72B0", "#55A868"]
    x = np.arange(len(keys))
    w = 0.5

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.suptitle(f"Linear-Baseline (RePaint r={r}) vs Autoencoder-Only (single forward pass)  "
                 f"T={T} / stride={stride}  —  {n_seeds} seeds", fontsize=12)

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
    _bar(axes[3], times, None, "Mean Inference Time / seed",  "Seconds","{:.3f}s")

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


def load_ae(checkpoint_path, device, base_ch=64):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = RepaintAutoencoder(in_ch=3, out_ch=2, base_ch=base_ch).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",              required=True)
    p.add_argument("--baseline_checkpoint", required=True)
    p.add_argument("--ae_checkpoint",       required=True)
    p.add_argument("--out_dir",             default="ae_only_vs_baseline")
    p.add_argument("--n_seeds",             type=int, default=20)
    p.add_argument("--T",                   type=int, default=1000)
    p.add_argument("--stride",              type=int, default=10)
    p.add_argument("--path_steps",          type=int, default=150)
    p.add_argument("--r",                   type=int, default=10)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    test_ds    = OceanCurrentDataset(args.pickle, split=2)
    land_mask  = test_ds.land_mask.numpy()
    ocean_mask = ~land_mask
    n_test     = len(test_ds)

    baseline_model, baseline_schedule, baseline_noise_std = load_repaint(args.baseline_checkpoint, device)
    baseline_diffusion = DDPM(T=args.T, beta_schedule=baseline_schedule,
                               noise_std=baseline_noise_std, device=device,
                               perceptual_weight=0.0)
    print(f"Linear-Baseline  : schedule={baseline_schedule}  noise_std={baseline_noise_std:.5f}")

    ae_model = load_ae(args.ae_checkpoint, device)
    print(f"Autoencoder-Only : {args.ae_checkpoint}")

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
        path_mask  = biased_walk_path(land_mask, n_steps=args.path_steps, seed=seed)
        x0_obs     = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        print(f"[{run_i+1:02d}/{n_total:02d}] seed={seed}  sample={sample_idx}  "
              f"path_cells={int(path_mask.sum())}", flush=True)
        row = [seed, sample_idx]

        # Linear-Baseline: RePaint r=N diffusion
        t0   = time.perf_counter()
        pred_base = repaint_infer(baseline_model, baseline_diffusion, x0_obs, path_mask,
                                   land_mask, r=args.r, device=device, stride=args.stride)
        t_base = time.perf_counter() - t0
        rmse_b, mag_b, ang_b = compute_errors(pred_base, true_np, ocean_mask)

        # Autoencoder-Only: single forward pass
        t0   = time.perf_counter()
        pred_ae = ae_infer(ae_model, x0_obs, path_mask, land_mask, device=device)
        t_ae = time.perf_counter() - t0
        rmse_a, mag_a, ang_a = compute_errors(pred_ae, true_np, ocean_mask)

        for name, rmse, mag, ang, t in [
            ("Linear-Baseline",  rmse_b, mag_b, ang_b, t_base),
            ("Autoencoder-Only", rmse_a, mag_a, ang_a, t_ae),
        ]:
            all_rmse[name].append(rmse)
            all_mag[name].append(mag)
            all_ang[name].append(ang)
            all_times[name].append(t)
            row += [rmse, mag, ang, t]
            print(f"  {name:<18}: rmse={rmse:.4f}  mag_err={mag:.4f}  "
                  f"angle_err={ang:6.2f}°  t={t:.3f}s", flush=True)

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
        f.write(f"Linear-Baseline (RePaint r={args.r}) vs Autoencoder-Only (single forward pass)  "
                f"T={args.T}  stride={args.stride}\n")
        f.write(f"Baseline checkpoint : {args.baseline_checkpoint}\n")
        f.write(f"AE       checkpoint : {args.ae_checkpoint}\n")
        f.write(f"N seeds             : {n_total}\n")
        f.write(f"Path steps          : {args.path_steps}\n\n")
        f.write(f"{'Model':<20} {'Mean RMSE':>10} {'Std RMSE':>9} "
                f"{'Mean MagErr':>12} {'Mean AngErr(deg)':>17} {'Mean Time(s)':>13}\n")
        f.write("-" * 88 + "\n")
        for k in MODEL_NAMES:
            rs, ms, as_, ts = all_rmse[k], all_mag[k], all_ang[k], all_times[k]
            f.write(f"{k:<20} {np.mean(rs):>10.4f} {np.std(rs):>9.4f} "
                    f"{np.mean(ms):>12.4f} {np.mean(as_):>17.2f} {np.mean(ts):>13.3f}\n")

    print(f"\nCSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")

    chart_path = os.path.join(args.out_dir, "bar_chart.png")
    save_bar_chart(all_rmse, all_mag, all_ang, all_times, args.T, args.stride,
                    n_total, chart_path, r=args.r)

    print("\nDone.")


if __name__ == "__main__":
    main()
