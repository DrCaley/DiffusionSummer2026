"""
infer_compare_dps_base_vs_timecond.py
======================================
Head-to-head comparison of the St. John base model vs the calendar
time-conditioned model, under Diffusion Posterior Sampling (DPS, zeta=0.04)
inference — same method/params used for the Physics-Informed vs
Linear-CurlDiv comparison (Repaint vs DPS/infer_compare_physics_vs_linear.py):
  T=1000, stride=10, step_size=0.04, 50 seeds/paths, path_steps=150.

Models:
  Base     — stjohn_best_model_20260703/best_model_linear.pt      (cond_dim=0)
  TimeCond — stjohn_timecond_model_20260706/best_model_linear.pt  (cond_dim=5,
             calendar features: [sin_hr, cos_hr, sin_doy, cos_doy, norm_days])

Ground truth / land mask come from data_tidal.pickle (test split); calendar
conditioning features come from the separately-saved test_calendar_feats.npy,
indexed by the same test-set sample index (both are aligned to the same
St. John test split — verified len(test_ds) == len(test_calendar_feats)).

DPS's reverse step needs to pass `cond` through the model call, which
diffusion.DDPM.p_sample_step does not support, so the reverse-step math is
inlined here (same formula as DDPM.p_sample_step / the repaint_r1 helpers in
infer_compare_timecond.py and infer_compare_3models.py).

Usage (run from /root/stjohn_tidal/ on the GPU box):
    python infer_compare_dps_base_vs_timecond.py \\
        --pickle data_tidal.pickle \\
        --calendar_feats test_calendar_feats.npy \\
        --base_checkpoint base_model.pt \\
        --tc_checkpoint   timecond_model.pt \\
        --out_dir infer_compare_dps_base_vs_timecond \\
        --n_seeds 50 --T 1000 --stride 10 --step_size 0.04 --path_steps 150
"""

import argparse
import csv
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint

SEEDS = list(range(0, 700, 7))  # up to 100 seeds: 0,7,14,...,693

MODEL_NAMES = ["Base", "TimeCond"]


# ── path generation (biased random walk, same as infer_compare_3models.py) ───

def biased_walk_path(land_mask, n_steps=150, seed=None, straight_bias=0.75):
    rng = np.random.default_rng(seed)
    H, W = land_mask.shape
    ocean_cells = list(zip(*np.where(~land_mask)))
    start = ocean_cells[rng.integers(len(ocean_cells))]
    r, c = int(start[0]), int(start[1])
    path_mask = np.zeros((H, W), dtype=bool)
    path_mask[r, c] = True
    all_dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    cur_dir = all_dirs[rng.integers(4)]
    visit_count = np.zeros((H, W), dtype=np.float32)
    visit_count[r, c] = 1.0
    for _ in range(n_steps - 1):
        valid = [(dr, dc) for dr, dc in all_dirs
                 if 0 <= r + dr < H and 0 <= c + dc < W and not land_mask[r + dr, c + dc]]
        if not valid:
            break
        side = (1.0 - straight_bias) / 2.0
        weights = []
        for dr, dc in valid:
            dot = dr * cur_dir[0] + dc * cur_dir[1]
            w = straight_bias if dot > 0 else (side if dot == 0 else 0.01)
            weights.append(w / (1.0 + visit_count[r + dr, c + dc]))
        weights = np.array(weights, dtype=float)
        weights /= weights.sum()
        idx = rng.choice(len(valid), p=weights)
        dr, dc = valid[idx]
        r, c = r + dr, c + dc
        cur_dir = (dr, dc)
        visit_count[r, c] += 1.0
        path_mask[r, c] = True
    return path_mask


# ── inference (DPS, zeta=0.04, cond-aware) ────────────────────────────────────

def dps_infer(model, diffusion, x0_known, path_mask, land_mask,
              cond=None, device="cpu", stride=1, step_size=0.04):
    H, W    = x0_known.shape[1:]
    x0_kn_t = x0_known.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_np = land_mask.numpy() if hasattr(land_mask, "numpy") else land_mask
    ocean_t = 1.0 - torch.from_numpy(land_np.astype(np.float32)).to(device)[None, None]
    cond_dev = cond.unsqueeze(0).to(device) if cond is not None else None

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        xt_in = xt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        eps = model(xt_in, t_vec, cond_dev) if cond_dev is not None else model(xt_in, t_vec)
        ab  = diffusion.alpha_bar[t_int]
        x0h = ((xt_in - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1.5, 1.5)
        nsq  = (known_t * (x0h - x0_kn_t) ** 2).sum()
        grad = torch.autograd.grad(nsq, xt_in)[0]

        with torch.no_grad():
            ab_prev = diffusion.alpha_bar[t_prev_int] if t_prev_int > 0 else torch.tensor(1.0, device=device)
            alpha_eff = ab / ab_prev
            beta_eff  = 1.0 - alpha_eff

            if t_int == 0:
                xt_unknown = x0h
            else:
                coef1 = ab_prev.sqrt() * beta_eff / (1.0 - ab)
                coef2 = alpha_eff.sqrt() * (1.0 - ab_prev) / (1.0 - ab)
                mean  = coef1 * x0h + coef2 * xt_in.detach()
                var   = (1.0 - ab_prev) / (1.0 - ab) * beta_eff
                xt_unknown = mean + var.sqrt() * torch.randn_like(xt) * diffusion.noise_std

            xt = (xt_unknown - (step_size / (nsq.sqrt().item() + 1e-8)) * grad.detach()) * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_errors(pred, truth, ocean_mask, eps=1e-8):
    """Returns (rmse, mag_err, angle_err_deg) over ocean pixels."""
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

def save_bar_chart(all_rmse, all_mag, all_ang, all_times, T, stride, step_size, n_seeds, out_path):
    keys   = list(all_rmse.keys())
    rmse   = [np.mean(all_rmse[k]) for k in keys]
    rstd   = [np.std(all_rmse[k])  for k in keys]
    mag    = [np.mean(all_mag[k])  for k in keys]
    mstd   = [np.std(all_mag[k])   for k in keys]
    ang    = [np.mean(all_ang[k])  for k in keys]
    astd   = [np.std(all_ang[k])   for k in keys]
    times  = [np.mean(all_times[k]) for k in keys]

    colors = ["#4C72B0", "#DD8452"]
    x = np.arange(len(keys))
    w = 0.5

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.suptitle(f"St. John Base vs TimeCond  —  DPS zeta={step_size}  "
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
    _bar(axes[3], times, None, "Mean Inference Time / seed",  "Seconds","{:.1f}s")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {out_path}")


# ── model loading ──────────────────────────────────────────────────────────────

def load_model(checkpoint_path, device, label=""):
    ckpt      = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch   = ckpt_args.get("base_ch",  64)
    time_dim  = ckpt_args.get("time_dim", 256)

    cond_dim = ckpt_args.get("cond_dim", 0)
    for k, v in ckpt["model"].items():
        if "cond_mlp.0.weight" in k:
            cond_dim = v.shape[1]
            break

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim, cond_dim=cond_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    schedule  = ckpt.get("schedule", "linear")
    noise_std = float(ckpt.get("noise_std", 1.0))
    print(f"  {label}: cond_dim={cond_dim}  schedule={schedule}  noise_std={noise_std:.5f}")
    return model, schedule, noise_std, cond_dim


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",           required=True)
    p.add_argument("--calendar_feats",   required=True)
    p.add_argument("--base_checkpoint",  required=True)
    p.add_argument("--tc_checkpoint",    required=True)
    p.add_argument("--out_dir",          default="compare_dps_base_vs_timecond")
    p.add_argument("--n_seeds",          type=int, default=50)
    p.add_argument("--T",                type=int, default=1000)
    p.add_argument("--stride",           type=int, default=10)
    p.add_argument("--step_size",        type=float, default=0.04)
    p.add_argument("--path_steps",       type=int, default=150)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    test_ds    = OceanCurrentDataset(args.pickle, split=2)
    land_mask  = test_ds.land_mask.numpy()
    ocean_mask = ~land_mask
    n_test     = len(test_ds)

    cal_feats = torch.from_numpy(np.load(args.calendar_feats)).float()
    assert cal_feats.shape[0] == n_test, \
        f"calendar_feats rows ({cal_feats.shape[0]}) != test set size ({n_test})"

    print("\nLoading models:")
    base_model, base_schedule, base_noise_std, _ = load_model(args.base_checkpoint, device, "Base")
    tc_model,   tc_schedule,   tc_noise_std,   _ = load_model(args.tc_checkpoint,   device, "TimeCond")

    base_diffusion = DDPM(T=args.T, beta_schedule=base_schedule, noise_std=base_noise_std,
                           device=device, curl_div_weight=0.0)
    tc_diffusion   = DDPM(T=args.T, beta_schedule=tc_schedule, noise_std=tc_noise_std,
                           device=device, curl_div_weight=0.0)

    MODELS = {
        "Base":     (base_model, base_diffusion, None),
        "TimeCond": (tc_model,   tc_diffusion,   "cal"),
    }

    all_rmse  = {k: [] for k in MODEL_NAMES}
    all_mag   = {k: [] for k in MODEL_NAMES}
    all_ang   = {k: [] for k in MODEL_NAMES}
    all_times = {k: [] for k in MODEL_NAMES}
    rows = []

    seeds = SEEDS[:args.n_seeds]
    n_total = len(seeds)
    print(f"\nSeeds ({n_total}): {seeds}\n", flush=True)

    for run_i, seed in enumerate(seeds):
        sample_idx = seed % n_test
        x0_true, _tidal_feat = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path(land_mask, n_steps=args.path_steps, seed=seed)
        x0_obs     = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0
        cal_feat   = cal_feats[sample_idx]

        print(f"[{run_i+1:02d}/{n_total:02d}] seed={seed}  sample={sample_idx}  "
              f"path_cells={int(path_mask.sum())}", flush=True)
        row = [seed, sample_idx]

        for model_name in MODEL_NAMES:
            model, diffusion, cond_kind = MODELS[model_name]
            cond = cal_feat if cond_kind == "cal" else None

            t0   = time.perf_counter()
            pred = dps_infer(model, diffusion, x0_obs, path_mask, land_mask,
                              cond=cond, device=device, stride=args.stride,
                              step_size=args.step_size)
            t    = time.perf_counter() - t0
            rmse, mag_err, ang_err = compute_errors(pred, true_np, ocean_mask)

            all_rmse[model_name].append(rmse)
            all_mag[model_name].append(mag_err)
            all_ang[model_name].append(ang_err)
            all_times[model_name].append(t)
            row += [rmse, mag_err, ang_err, t]
            print(f"  {model_name:<10}: rmse={rmse:.4f}  mag_err={mag_err:.4f}  "
                  f"angle_err={ang_err:6.2f}°  t={t:.1f}s", flush=True)

        rows.append(row)

    # ── CSV
    csv_path = os.path.join(args.out_dir, "results.csv")
    header = ["seed", "test_idx"]
    for model_name in MODEL_NAMES:
        key = model_name.replace(" ", "_")
        header += [f"{key}_rmse", f"{key}_mag_err", f"{key}_angle_err_deg", f"{key}_time"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # ── Summary
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"St. John Base vs TimeCond  —  DPS zeta={args.step_size}  "
                f"T={args.T}  stride={args.stride}\n")
        f.write(f"Base     checkpoint : {args.base_checkpoint}\n")
        f.write(f"TimeCond checkpoint : {args.tc_checkpoint}\n")
        f.write(f"N seeds             : {n_total}\n")
        f.write(f"Path steps          : {args.path_steps}\n\n")
        f.write(f"{'Model':<12} {'Mean RMSE':>10} {'Std RMSE':>9} "
                f"{'Mean MagErr':>12} {'Mean AngErr(deg)':>17} {'Mean Time(s)':>13}\n")
        f.write("-" * 80 + "\n")
        for k in MODEL_NAMES:
            rs, ms, as_, ts = all_rmse[k], all_mag[k], all_ang[k], all_times[k]
            f.write(f"{k:<12} {np.mean(rs):>10.4f} {np.std(rs):>9.4f} "
                    f"{np.mean(ms):>12.4f} {np.mean(as_):>17.2f} {np.mean(ts):>13.2f}\n")

    print(f"\nCSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")

    # ── Bar chart
    chart_path = os.path.join(args.out_dir, "bar_chart.png")
    save_bar_chart(all_rmse, all_mag, all_ang, all_times, args.T, args.stride,
                    args.step_size, n_total, chart_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
