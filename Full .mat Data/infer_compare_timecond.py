"""
infer_compare_timecond.py
=========================
Compare base DDPM model vs time-conditioned model on the St. John test set.

Runs RePaint r=1 inference (biased-walk path) for N_SAMPLES × N_SEEDS pairs,
computes ocean-pixel RMSE, and saves plots + a CSV summary.

Usage (run from /root/stjohn_ddpm/):
    python -u infer_compare_timecond.py
or with custom paths:
    python -u infer_compare_timecond.py \
        --pickle  /root/stjohn_ddpm/data_timecond.pickle \
        --ckpt_base /root/stjohn_ddpm/checkpoints_linear/best_model_linear.pt \
        --ckpt_tc   /root/stjohn_ddpm/checkpoints_timecond/best_model_linear.pt \
        --out_dir   /root/stjohn_ddpm/infer_compare_results
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths (defaults for running on remote server) ─────────────────────────
DEFAULT_PICKLE    = "/root/stjohn_ddpm/data_timecond.pickle"
DEFAULT_CKPT_BASE = "/root/stjohn_ddpm/checkpoints_linear/best_model_linear.pt"
DEFAULT_CKPT_TC   = "/root/stjohn_ddpm/checkpoints_timecond/best_model_linear.pt"
DEFAULT_OUT_DIR   = "/root/stjohn_ddpm/infer_compare_results"

sys.path.insert(0, "/root/stjohn_ddpm")


# ── Local imports ──────────────────────────────────────────────────────────
from dataset       import OceanCurrentDataset
from repaint_model import Repaint
from diffusion     import DDPM


# ── Path generation ────────────────────────────────────────────────────────

def biased_walk_path(land_mask, n_steps=150, seed=None, straight_bias=0.75):
    rng = np.random.default_rng(seed)
    H, W = land_mask.shape
    ocean_cells = list(zip(*np.where(~land_mask)))
    if not ocean_cells:
        raise ValueError("No ocean cells in land_mask.")
    start = ocean_cells[rng.integers(len(ocean_cells))]
    r, c = int(start[0]), int(start[1])
    path_mask = np.zeros((H, W), dtype=bool)
    path_mask[r, c] = True
    all_dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    cur_dir = all_dirs[rng.integers(4)]
    visit_count = np.zeros((H, W), dtype=np.float32)
    visit_count[r, c] = 1.0
    for _ in range(n_steps - 1):
        valid = [
            (dr, dc) for dr, dc in all_dirs
            if 0 <= r + dr < H and 0 <= c + dc < W and not land_mask[r + dr, c + dc]
        ]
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
        path_mask[r, c] = True
        visit_count[r, c] += 1.0
        cur_dir = (dr, dc)
    return path_mask


# ── Inference ──────────────────────────────────────────────────────────────

@torch.no_grad()
def repaint_r1(model, diffusion, x0, path_mask, land_mask_tensor,
               cond=None, device="cpu", stride=10):
    """
    RePaint r=1 (no resampling).
    x0: (2, H, W) tensor
    path_mask: (H, W) bool ndarray — known cells
    land_mask_tensor: (H, W) bool tensor — land cells
    cond: (cond_dim,) tensor or None
    """
    H, W = x0.shape[1:]
    x0_dev   = x0.unsqueeze(0).to(device)                                  # (1,2,H,W)
    known_t  = torch.from_numpy(path_mask).float().to(device)[None, None]  # (1,1,H,W)
    land_np  = land_mask_tensor.numpy() if hasattr(land_mask_tensor, "numpy") else land_mask_tensor
    land_t   = torch.from_numpy(land_np.astype(np.float32)).to(device)[None, None]
    ocean_t  = 1.0 - land_t

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    T  = diffusion.T
    timesteps = list(range(0, T, stride))

    cond_dev = None
    if cond is not None:
        cond_dev = cond.unsqueeze(0).to(device)  # (1, cond_dim)

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        B = xt.shape[0]
        t_tensor = torch.full((B,), t_int, device=device, dtype=torch.long)

        # Predict noise — pass conditioning when available
        if cond_dev is not None:
            pred_noise = model(xt, t_tensor, cond_dev)
        else:
            pred_noise = model(xt, t_tensor)

        # DDPM reverse step (eq. 11 of Ho et al. 2020, extended for stride)
        ab      = diffusion.alpha_bar[t_int]
        ab_prev = (diffusion.alpha_bar[t_prev_int]
                   if t_prev_int > 0 else torch.tensor(1.0, device=device))
        alpha_eff = ab / ab_prev
        beta_eff  = 1.0 - alpha_eff

        x0_pred = (xt - (1.0 - ab).sqrt() * pred_noise) / ab.sqrt()
        x0_pred = x0_pred.clamp(-1.5, 1.5)

        if t_int == 0:
            xt_unknown = x0_pred
        else:
            coef1 = ab_prev.sqrt() * beta_eff / (1.0 - ab)
            coef2 = alpha_eff.sqrt() * (1.0 - ab_prev) / (1.0 - ab)
            mean  = coef1 * x0_pred + coef2 * xt
            var   = (1.0 - ab_prev) / (1.0 - ab) * beta_eff
            xt_unknown = mean + var.sqrt() * torch.randn_like(xt) * diffusion.noise_std

        # RePaint merge: known cells get forward-noised ground truth
        t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
        xt_known_noisy, _ = diffusion.q_sample(x0_dev, t_prev_t)
        xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
        xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()  # (2, H, W)


# ── Model loading ──────────────────────────────────────────────────────────

def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch  = ckpt_args.get("base_ch",  64)
    time_dim = ckpt_args.get("time_dim", 256)
    T        = ckpt_args.get("T",        1000)
    schedule = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std", 1.0)

    # Auto-detect cond_dim from state-dict
    cond_dim = 0
    for k, v in ckpt["model"].items():
        if "cond_mlp.0.weight" in k:
            cond_dim = v.shape[1]
            break

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim,
                    cond_dim=cond_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  Loaded {os.path.basename(ckpt_path)}: "
          f"cond_dim={cond_dim}, schedule={schedule}, T={T}, noise_std={noise_std:.5f}")
    return model, T, schedule, float(noise_std), cond_dim


# ── Metric ─────────────────────────────────────────────────────────────────

def ocean_rmse(pred, gt, land_mask_np):
    ocean = ~land_mask_np
    diff  = (pred[:, ocean] - gt[:, ocean]) ** 2
    return float(np.sqrt(diff.mean()))


# ── Main ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",    default=DEFAULT_PICKLE)
    p.add_argument("--ckpt_base", default=DEFAULT_CKPT_BASE)
    p.add_argument("--ckpt_tc",   default=DEFAULT_CKPT_TC)
    p.add_argument("--out_dir",   default=DEFAULT_OUT_DIR)
    p.add_argument("--n_samples", type=int, default=20)
    p.add_argument("--n_seeds",   type=int, default=3)
    p.add_argument("--stride",    type=int, default=10,
                   help="Diffusion stride (default 10 → 100 steps for T=1000)")
    p.add_argument("--path_steps", type=int, default=150)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Device : {device}")
    print(f"Output : {args.out_dir}\n")

    # ── Data
    print(f"Loading test split from {args.pickle} ...")
    test_ds       = OceanCurrentDataset(args.pickle, split=2)
    land_mask_np  = test_ds.land_mask.numpy()
    print(f"  Test samples : {len(test_ds)}")

    # ── Models
    print("\nLoading models:")
    model_base, T_b, sched_b, ns_b, _ = load_model(args.ckpt_base, device)
    model_tc,   T_t, sched_t, ns_t, _ = load_model(args.ckpt_tc,   device)

    ddpm_base = DDPM(T=T_b, beta_schedule=sched_b, device=device,
                     noise_std=ns_b, curl_div_weight=0.0)
    ddpm_tc   = DDPM(T=T_t, beta_schedule=sched_t, device=device,
                     noise_std=ns_t, curl_div_weight=0.0)

    # ── Evenly-spaced test indices
    indices = np.linspace(0, len(test_ds) - 1, args.n_samples, dtype=int)

    print(f"\nRunning inference: {args.n_samples} samples × {args.n_seeds} seeds")
    print(f"  stride={args.stride}, path_steps={args.path_steps}")
    print(f"  {'sample_idx':>10}  {'rmse_base':>10}  {'rmse_tc':>10}  {'Δ':>10}")
    print("  " + "-" * 45)

    csv_rows       = []
    rmse_base_all  = []
    rmse_tc_all    = []

    for si, idx in enumerate(indices):
        item  = test_ds[idx]
        x0, feat = item   # (2,H,W), (5,)
        x0_np    = x0.numpy()

        seeds_base = []
        seeds_tc   = []

        for seed in range(args.n_seeds):
            path = biased_walk_path(land_mask_np, n_steps=args.path_steps,
                                    seed=seed * 100 + si)

            t0 = time.time()
            pred_base = repaint_r1(model_base, ddpm_base, x0, path,
                                   test_ds.land_mask, cond=None,
                                   device=device, stride=args.stride)
            t_base = time.time() - t0

            t0 = time.time()
            pred_tc = repaint_r1(model_tc, ddpm_tc, x0, path,
                                 test_ds.land_mask, cond=feat,
                                 device=device, stride=args.stride)
            t_tc = time.time() - t0

            r_base = ocean_rmse(pred_base, x0_np, land_mask_np)
            r_tc   = ocean_rmse(pred_tc,   x0_np, land_mask_np)

            seeds_base.append(r_base)
            seeds_tc.append(r_tc)
            csv_rows.append({
                "sample_idx": int(idx), "seed": seed,
                "rmse_base": r_base,    "rmse_tc": r_tc,
                "t_base_s":  t_base,    "t_tc_s":  t_tc,
            })

        avg_b = float(np.mean(seeds_base))
        avg_t = float(np.mean(seeds_tc))
        rmse_base_all.extend(seeds_base)
        rmse_tc_all.extend(seeds_tc)
        delta = avg_t - avg_b
        print(f"  {idx:>10}  {avg_b:>10.5f}  {avg_t:>10.5f}  {delta:>+10.5f}")

    # ── Summary
    mean_b = float(np.mean(rmse_base_all))
    mean_t = float(np.mean(rmse_tc_all))
    print(f"\n{'='*50}")
    print(f"  Mean RMSE — base     : {mean_b:.5f}")
    print(f"  Mean RMSE — timecond : {mean_t:.5f}")
    print(f"  Δ (tc − base)        : {mean_t - mean_b:+.5f}")
    print(f"  Winner               : {'timecond' if mean_t < mean_b else 'base'}")
    print(f"{'='*50}")

    # ── CSV
    csv_path = os.path.join(args.out_dir, "rmse_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nCSV : {csv_path}")

    # ── Bar plot
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Base", "TimeCond"], [mean_b, mean_t],
                  color=["steelblue", "darkorange"], edgecolor="black")
    for bar, val in zip(bars, [mean_b, mean_t]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + max(mean_b, mean_t) * 0.005,
                f"{val:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean RMSE (ocean pixels)")
    ax.set_title(f"RePaint r=1  |  {args.n_samples} samples × {args.n_seeds} seeds")
    plt.tight_layout()
    bar_path = os.path.join(args.out_dir, "rmse_comparison.png")
    fig.savefig(bar_path, dpi=150)
    plt.close()
    print(f"Bar  : {bar_path}")

    # ── Per-sample line plot
    per_b = [np.mean([r["rmse_base"] for r in csv_rows if r["sample_idx"] == int(i)])
             for i in indices]
    per_t = [np.mean([r["rmse_tc"]   for r in csv_rows if r["sample_idx"] == int(i)])
             for i in indices]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(args.n_samples), per_b, "o-", label="Base",     color="steelblue")
    ax.plot(range(args.n_samples), per_t, "s-", label="TimeCond", color="darkorange")
    ax.set_xlabel("Test sample index (evenly spaced across test split)")
    ax.set_ylabel("Mean RMSE (ocean pixels)")
    ax.set_title("Per-sample RMSE: Base vs TimeCond")
    ax.legend()
    plt.tight_layout()
    line_path = os.path.join(args.out_dir, "rmse_per_sample.png")
    fig.savefig(line_path, dpi=150)
    plt.close()
    print(f"Line : {line_path}")

    # ── Scatter: base RMSE vs tc RMSE (per run)
    all_b = [r["rmse_base"] for r in csv_rows]
    all_t = [r["rmse_tc"]   for r in csv_rows]
    lo = min(min(all_b), min(all_t))
    hi = max(max(all_b), max(all_t))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(all_b, all_t, alpha=0.5, color="darkorange", edgecolors="none", s=20)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, label="y=x")
    ax.set_xlabel("RMSE base")
    ax.set_ylabel("RMSE timecond")
    ax.set_title("Base vs TimeCond RMSE per run")
    ax.legend()
    plt.tight_layout()
    scat_path = os.path.join(args.out_dir, "rmse_scatter.png")
    fig.savefig(scat_path, dpi=150)
    plt.close()
    print(f"Scatter: {scat_path}")

    print(f"\nDone. All results in {args.out_dir}")


if __name__ == "__main__":
    main()
