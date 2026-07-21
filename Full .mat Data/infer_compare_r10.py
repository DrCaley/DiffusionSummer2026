"""
infer_compare_r10.py
====================
Compare base vs time-conditioned DDPM using RePaint with r=10 resampling.

At each diffusion timestep the unknown region is reverse-stepped, merged
with the known path, then re-noised and repeated 10 times before advancing
to the next timestep (standard RePaint algorithm).

Usage (from /root/stjohn_ddpm/):
    python -u infer_compare_r10.py
"""

import csv
import os
import sys
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/root/stjohn_ddpm")

from dataset       import OceanCurrentDataset
from repaint_model import Repaint
from diffusion     import DDPM

# ── Config ─────────────────────────────────────────────────────────────────
PICKLE     = "/root/stjohn_ddpm/data_timecond.pickle"
CKPT_BASE  = "/root/stjohn_ddpm/checkpoints_linear/best_model_linear.pt"
CKPT_TC    = "/root/stjohn_ddpm/checkpoints_timecond/best_model_linear.pt"
OUT_DIR    = "/root/stjohn_ddpm/infer_compare_r10"
N_SAMPLES  = 10
N_SEEDS    = 1
STRIDE     = 10    # 100 reverse steps for T=1000
R          = 10    # RePaint resampling iterations per timestep
PATH_STEPS = 150
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


# ── Path generator ─────────────────────────────────────────────────────────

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
                 if 0 <= r+dr < H and 0 <= c+dc < W and not land_mask[r+dr, c+dc]]
        if not valid:
            break
        side = (1.0 - straight_bias) / 2.0
        weights = []
        for dr, dc in valid:
            dot = dr * cur_dir[0] + dc * cur_dir[1]
            w = straight_bias if dot > 0 else (side if dot == 0 else 0.01)
            weights.append(w / (1.0 + visit_count[r+dr, c+dc]))
        weights = np.array(weights, dtype=float)
        weights /= weights.sum()
        idx = rng.choice(len(valid), p=weights)
        dr, dc = valid[idx]
        r, c = r+dr, c+dc
        cur_dir = (dr, dc)
        visit_count[r, c] += 1.0
        path_mask[r, c] = True
    return path_mask


# ── Model loader ───────────────────────────────────────────────────────────

def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    base_ch   = a.get("base_ch", 64)
    time_dim  = a.get("time_dim", 256)
    T         = a.get("T", 1000)
    schedule  = ckpt.get("schedule", "linear")
    noise_std = float(ckpt.get("noise_std", 1.0))
    cond_dim  = 0
    for k, v in ckpt["model"].items():
        if "cond_mlp.0.weight" in k:
            cond_dim = v.shape[1]
            break
    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim,
                    cond_dim=cond_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  {os.path.basename(os.path.dirname(ckpt_path))}: "
          f"cond_dim={cond_dim}, schedule={schedule}, T={T}, "
          f"noise_std={noise_std:.5f}")
    return model, T, schedule, noise_std, cond_dim


# ── RePaint r=10 inference ─────────────────────────────────────────────────

@torch.no_grad()
def repaint_r10(model, diffusion, x0, path_mask, land_mask_tensor,
                cond=None, device="cpu", stride=10, r=10):
    """
    Full RePaint with r resampling steps per timestep.

    At each step t:
      for j in range(r):
          1. reverse step  → x_{t_prev}  (unknown region)
          2. merge         → known cells get q(x_{t_prev} | x0_known)
          3. if j < r-1 and t > 0: re-noise → q(x_t | x_{t_prev})  [resample]
      advance to t_prev
    """
    H, W = x0.shape[1:]
    x0_dev  = x0.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_np = land_mask_tensor.numpy()
    land_t  = torch.from_numpy(land_np.astype(np.float32)).to(device)[None, None]
    ocean_t = 1.0 - land_t

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    T  = diffusion.T
    timesteps = list(range(0, T, stride))

    cond_dev = cond.unsqueeze(0).to(device) if cond is not None else None

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i-1] if i > 0 else 0

        for j in range(r):
            B = xt.shape[0]
            t_tensor = torch.full((B,), t_int, device=device, dtype=torch.long)

            # Noise prediction
            if cond_dev is not None:
                pred_noise = model(xt, t_tensor, cond_dev)
            else:
                pred_noise = model(xt, t_tensor)

            # DDPM reverse step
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

            # Merge: known cells get q(x_{t_prev} | x0)
            t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
            xt_known_noisy, _ = diffusion.q_sample(x0_dev, t_prev_t)
            xt_merged = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
            xt_merged = xt_merged * ocean_t

            # Resample: re-noise back to t for next iteration
            if j < r - 1 and t_int > 0:
                xt = diffusion.q_sample_from_prev(xt_merged, t_int, t_prev_int) * ocean_t
            else:
                xt = xt_merged

    return xt.squeeze(0).cpu().numpy()  # (2, H, W)


# ── Metric ─────────────────────────────────────────────────────────────────

def ocean_rmse(pred, gt, land_mask_np):
    ocean = ~land_mask_np
    return float(np.sqrt(((pred[:, ocean] - gt[:, ocean]) ** 2).mean()))


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Device  : {DEVICE}")
    print(f"RePaint : r={R}, stride={STRIDE}")
    print(f"Output  : {OUT_DIR}\n")

    print(f"Loading test split from {PICKLE} ...")
    test_ds      = OceanCurrentDataset(PICKLE, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    print(f"  Test samples : {len(test_ds)}\n")

    print("Loading models:")
    model_base, T_b, sched_b, ns_b, _ = load_model(CKPT_BASE, DEVICE)
    model_tc,   T_t, sched_t, ns_t, _ = load_model(CKPT_TC,   DEVICE)

    ddpm_base = DDPM(T=T_b, beta_schedule=sched_b, device=DEVICE,
                     noise_std=ns_b, curl_div_weight=0.0)
    ddpm_tc   = DDPM(T=T_t, beta_schedule=sched_t, device=DEVICE,
                     noise_std=ns_t, curl_div_weight=0.0)

    indices = np.linspace(0, len(test_ds) - 1, N_SAMPLES, dtype=int)

    csv_rows      = []
    rmse_base_all = []
    rmse_tc_all   = []

    print(f"Running: {N_SAMPLES} samples × {N_SEEDS} seed(s) × r={R}")
    print(f"  {'idx':>6}  {'rmse_base':>10}  {'rmse_tc':>10}  {'Δ':>10}  {'t_base':>8}  {'t_tc':>8}")
    print("  " + "-"*58)

    for si, idx in enumerate(indices):
        x0, feat = test_ds[idx]
        x0_np = x0.numpy()

        seeds_base = []
        seeds_tc   = []

        for seed in range(N_SEEDS):
            path = biased_walk_path(land_mask_np, n_steps=PATH_STEPS,
                                    seed=seed * 100 + si)

            t0 = time.time()
            pred_base = repaint_r10(model_base, ddpm_base, x0, path,
                                    test_ds.land_mask, cond=None,
                                    device=DEVICE, stride=STRIDE, r=R)
            t_base = time.time() - t0

            t0 = time.time()
            pred_tc = repaint_r10(model_tc, ddpm_tc, x0, path,
                                  test_ds.land_mask, cond=feat,
                                  device=DEVICE, stride=STRIDE, r=R)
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
        rmse_base_all.append(avg_b)
        rmse_tc_all.append(avg_t)
        delta = avg_t - avg_b
        print(f"  {idx:>6}  {avg_b:>10.5f}  {avg_t:>10.5f}  {delta:>+10.5f}"
              f"  {t_base:>7.1f}s  {t_tc:>7.1f}s")

    mean_b = float(np.mean(rmse_base_all))
    mean_t = float(np.mean(rmse_tc_all))
    print(f"\n{'='*52}")
    print(f"  Mean RMSE — base     : {mean_b:.5f}")
    print(f"  Mean RMSE — timecond : {mean_t:.5f}")
    print(f"  Δ (tc − base)        : {mean_t - mean_b:+.5f}")
    print(f"  Winner               : {'timecond' if mean_t < mean_b else 'base'}")
    print(f"{'='*52}")

    # CSV
    csv_path = os.path.join(OUT_DIR, "rmse_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Bar plot
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Base", "TimeCond"], [mean_b, mean_t],
                  color=["steelblue", "darkorange"], edgecolor="black")
    for bar, val in zip(bars, [mean_b, mean_t]):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + max(mean_b, mean_t)*0.005,
                f"{val:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean RMSE (ocean pixels)")
    ax.set_title(f"RePaint r={R}  |  {N_SAMPLES} samples × {N_SEEDS} seed")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "rmse_bar.png"), dpi=150)
    plt.close()

    # Per-sample line
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(N_SAMPLES), rmse_base_all, "o-", label="Base",     color="steelblue")
    ax.plot(range(N_SAMPLES), rmse_tc_all,   "s-", label="TimeCond", color="darkorange")
    ax.set_xlabel("Test sample")
    ax.set_ylabel("RMSE (ocean pixels)")
    ax.set_title(f"Per-sample RMSE — RePaint r={R}")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "rmse_per_sample.png"), dpi=150)
    plt.close()

    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
