"""
sd_compare.py
=============
Compute Schedule Deviation (NeurIPS 2025) for the base and time-conditioned
St. John DDPM models and compare them side-by-side.

Schedule Deviation (SD) measures how rapidly the model's per-step denoised
estimate x0_pred(t) changes during the reverse diffusion process:

  SD_t = ||x0_pred(t) - x0_pred(t-1)||_F / (||x0_pred(t-1)||_F + ε)

  mean SD = (1/T) Σ_t SD_t

A model that is perfectly denoising should produce a stable, monotonically
refining x0_pred trajectory (low SD). Deviation from this indicates the
conditional distribution is pulling the prediction away from the idealized
denoising path.

Usage (run from /root/stjohn_ddpm/):
    python -u /root/stjohn_ddpm/sd_compare.py
"""

import os
import sys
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
OUT_DIR    = "/root/stjohn_ddpm/sd_compare_results"
N_SAMPLES  = 20   # test samples to evaluate
N_SEEDS    = 3    # path seeds per sample
STRIDE     = 10   # reverse-diffusion stride (100 steps for T=1000)
PATH_STEPS = 150  # robot walk length
EPS        = 1e-8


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
            w = straight_bias if dot > 0 else (side if dot == 0 else side * 0.05)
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
    base_ch  = a.get("base_ch", 64)
    time_dim = a.get("time_dim", 256)
    T        = a.get("T", 1000)
    schedule = ckpt.get("schedule", "linear")
    noise_std = float(ckpt.get("noise_std", 1.0))
    # detect cond_dim from state dict
    cond_dim = 0
    for k, v in ckpt["model"].items():
        if "cond_mlp.0.weight" in k:
            cond_dim = v.shape[1]
            break
    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim,
                    cond_dim=cond_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  {os.path.basename(os.path.dirname(ckpt_path))}: "
          f"cond_dim={cond_dim}, schedule={schedule}, T={T}, noise_std={noise_std:.5f}")
    return model, T, schedule, noise_std, cond_dim


# ── SD computation ─────────────────────────────────────────────────────────

@torch.no_grad()
def compute_sd(model, diffusion, x0, path_mask, land_mask_tensor,
               cond=None, device="cpu", stride=10):
    """
    Run one full RePaint r=1 reverse pass, recording x0_pred at every step.
    Returns per-step SD array and the mean SD scalar.

    x0: (2, H, W) tensor
    path_mask: (H, W) bool ndarray
    land_mask_tensor: (H, W) bool tensor
    cond: (cond_dim,) tensor or None
    """
    H, W = x0.shape[1:]
    x0_dev  = x0.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_np = land_mask_tensor.numpy()
    land_t  = torch.from_numpy(land_np.astype(np.float32)).to(device)[None, None]
    ocean_t = 1.0 - land_t
    ocean_np = ~land_np  # (H, W) bool

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    T  = diffusion.T
    timesteps = list(range(0, T, stride))

    cond_dev = cond.unsqueeze(0).to(device) if cond is not None else None

    x0_preds = []  # store CPU numpy x0_pred at each reverse step

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i-1] if i > 0 else 0

        B = xt.shape[0]
        t_tensor = torch.full((B,), t_int, device=device, dtype=torch.long)

        # Noise prediction
        if cond_dev is not None:
            pred_noise = model(xt, t_tensor, cond_dev)
        else:
            pred_noise = model(xt, t_tensor)

        # Recover x0_pred
        ab = diffusion.alpha_bar[t_int]
        x0_pred = (xt - (1.0 - ab).sqrt() * pred_noise) / ab.sqrt()
        x0_pred = x0_pred.clamp(-1.5, 1.5)
        x0_preds.append(x0_pred.squeeze(0).cpu().numpy())  # (2, H, W)

        # RePaint reverse step
        ab_prev   = diffusion.alpha_bar[t_prev_int] if t_prev_int > 0 else torch.tensor(1.0, device=device)
        alpha_eff = ab / ab_prev
        beta_eff  = 1.0 - alpha_eff

        if t_int == 0:
            xt_unknown = x0_pred
        else:
            coef1 = ab_prev.sqrt() * beta_eff / (1.0 - ab)
            coef2 = alpha_eff.sqrt() * (1.0 - ab_prev) / (1.0 - ab)
            mean  = coef1 * x0_pred + coef2 * xt
            var   = (1.0 - ab_prev) / (1.0 - ab) * beta_eff
            xt_unknown = mean + var.sqrt() * torch.randn_like(xt) * diffusion.noise_std

        t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
        xt_known_noisy, _ = diffusion.q_sample(x0_dev, t_prev_t)
        xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
        xt = xt * ocean_t

    # Compute per-step SD over ocean pixels
    per_step_sd = []
    for k in range(1, len(x0_preds)):
        a = x0_preds[k-1]  # (2, H, W)
        b = x0_preds[k]
        diff_norm = np.sqrt(((b - a)[:, ocean_np] ** 2).sum())
        denom     = np.sqrt((a[:, ocean_np] ** 2).sum()) + EPS
        per_step_sd.append(diff_norm / denom)

    mean_sd = float(np.mean(per_step_sd)) if per_step_sd else 0.0
    return np.array(per_step_sd), mean_sd


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Device : {device}")
    print(f"Output : {OUT_DIR}\n")

    # Data
    print(f"Loading test split from {PICKLE} ...")
    test_ds      = OceanCurrentDataset(PICKLE, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    print(f"  Test samples : {len(test_ds)}\n")

    # Models
    print("Loading models:")
    model_base, T_b, sched_b, ns_b, _ = load_model(CKPT_BASE, device)
    model_tc,   T_t, sched_t, ns_t, _ = load_model(CKPT_TC,   device)

    ddpm_base = DDPM(T=T_b, beta_schedule=sched_b, device=device,
                     noise_std=ns_b, curl_div_weight=0.0)
    ddpm_tc   = DDPM(T=T_t, beta_schedule=sched_t, device=device,
                     noise_std=ns_t, curl_div_weight=0.0)

    indices = np.linspace(0, len(test_ds) - 1, N_SAMPLES, dtype=int)

    all_sd_base = []
    all_sd_tc   = []
    # Store mean per-step SD curves (averaged over samples×seeds) for plotting
    perstep_base = []
    perstep_tc   = []

    print(f"Running SD: {N_SAMPLES} samples × {N_SEEDS} seeds (stride={STRIDE})\n")
    print(f"  {'idx':>5}  {'sd_base':>10}  {'sd_tc':>10}  {'Δ':>10}")
    print("  " + "-"*40)

    for si, idx in enumerate(indices):
        item   = test_ds[idx]
        x0, feat = item   # (2,H,W), (5,)

        sdb_runs = []
        sdt_runs = []
        ps_b_runs = []
        ps_t_runs = []

        for seed in range(N_SEEDS):
            path = biased_walk_path(land_mask_np, n_steps=PATH_STEPS,
                                    seed=seed * 100 + si)

            ps_b, mean_b = compute_sd(model_base, ddpm_base, x0, path,
                                      test_ds.land_mask, cond=None,
                                      device=device, stride=STRIDE)
            ps_t, mean_t = compute_sd(model_tc, ddpm_tc, x0, path,
                                      test_ds.land_mask, cond=feat,
                                      device=device, stride=STRIDE)

            sdb_runs.append(mean_b)
            sdt_runs.append(mean_t)
            ps_b_runs.append(ps_b)
            ps_t_runs.append(ps_t)

        avg_b = float(np.mean(sdb_runs))
        avg_t = float(np.mean(sdt_runs))
        all_sd_base.append(avg_b)
        all_sd_tc.append(avg_t)

        # Average per-step curves across seeds (pad/trim to same length)
        min_len = min(len(p) for p in ps_b_runs + ps_t_runs)
        perstep_base.append(np.mean([p[:min_len] for p in ps_b_runs], axis=0))
        perstep_tc.append(np.mean([p[:min_len] for p in ps_t_runs], axis=0))

        delta = avg_t - avg_b
        print(f"  {idx:>5}  {avg_b:>10.5f}  {avg_t:>10.5f}  {delta:>+10.5f}")

    grand_b = float(np.mean(all_sd_base))
    grand_t = float(np.mean(all_sd_tc))
    print(f"\n{'='*45}")
    print(f"  Mean SD — base     : {grand_b:.5f}")
    print(f"  Mean SD — timecond : {grand_t:.5f}")
    print(f"  Δ (tc − base)      : {grand_t - grand_b:+.5f}")
    print(f"  More deviant       : {'timecond' if grand_t > grand_b else 'base'}")
    print(f"{'='*45}\n")

    # ── Save numpy arrays
    np.save(os.path.join(OUT_DIR, "sd_base.npy"),   np.array(all_sd_base))
    np.save(os.path.join(OUT_DIR, "sd_tc.npy"),     np.array(all_sd_tc))
    np.save(os.path.join(OUT_DIR, "perstep_base.npy"), np.array(perstep_base))
    np.save(os.path.join(OUT_DIR, "perstep_tc.npy"),   np.array(perstep_tc))

    # ── Plot 1: mean SD per sample (line)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(N_SAMPLES), all_sd_base, "o-", label=f"Base (μ={grand_b:.4f})",
            color="steelblue")
    ax.plot(range(N_SAMPLES), all_sd_tc,   "s-", label=f"TimeCond (μ={grand_t:.4f})",
            color="darkorange")
    ax.set_xlabel("Test sample (evenly spaced across test split)")
    ax.set_ylabel("Mean Schedule Deviation")
    ax.set_title("Schedule Deviation per sample: Base vs TimeCond")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sd_per_sample.png"), dpi=150)
    plt.close()

    # ── Plot 2: bar chart
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Base", "TimeCond"], [grand_b, grand_t],
                  color=["steelblue", "darkorange"], edgecolor="black")
    for bar, val in zip(bars, [grand_b, grand_t]):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + max(grand_b, grand_t)*0.005,
                f"{val:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean Schedule Deviation")
    ax.set_title(f"Schedule Deviation  |  {N_SAMPLES} samples × {N_SEEDS} seeds")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sd_bar.png"), dpi=150)
    plt.close()

    # ── Plot 3: mean per-step SD curve (time → t=0)
    curve_b = np.mean(perstep_base, axis=0)
    curve_t = np.mean(perstep_tc,   axis=0)
    steps   = np.arange(len(curve_b))
    T_total = T_b
    t_axis  = T_total - steps * STRIDE  # approximate timestep (high→low)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_axis, curve_b, label="Base",     color="steelblue", linewidth=1.2)
    ax.plot(t_axis, curve_t, label="TimeCond", color="darkorange", linewidth=1.2)
    ax.invert_xaxis()
    ax.set_xlabel("Diffusion timestep t (decreasing → denoising direction)")
    ax.set_ylabel("Schedule Deviation SD_t")
    ax.set_title("Per-step Schedule Deviation trajectory")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sd_perstep_curve.png"), dpi=150)
    plt.close()

    # ── Plot 4: scatter base vs tc per sample
    lo = min(min(all_sd_base), min(all_sd_tc))
    hi = max(max(all_sd_base), max(all_sd_tc))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(all_sd_base, all_sd_tc, color="darkorange", edgecolors="none", s=30, alpha=0.8)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, label="y=x")
    ax.set_xlabel("SD base")
    ax.set_ylabel("SD timecond")
    ax.set_title("Schedule Deviation: Base vs TimeCond per sample")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sd_scatter.png"), dpi=150)
    plt.close()

    # ── Text summary
    summary_path = os.path.join(OUT_DIR, "sd_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Schedule Deviation Comparison: Base vs TimeCond\n")
        f.write(f"N_SAMPLES={N_SAMPLES}, N_SEEDS={N_SEEDS}, STRIDE={STRIDE}\n\n")
        f.write(f"{'idx':>6}  {'sd_base':>10}  {'sd_tc':>10}  {'delta':>10}\n")
        for i, idx in enumerate(indices):
            f.write(f"{idx:>6}  {all_sd_base[i]:>10.5f}  {all_sd_tc[i]:>10.5f}"
                    f"  {all_sd_tc[i]-all_sd_base[i]:>+10.5f}\n")
        f.write(f"\nMean SD base     : {grand_b:.5f}\n")
        f.write(f"Mean SD timecond : {grand_t:.5f}\n")
        f.write(f"Δ (tc − base)    : {grand_t - grand_b:+.5f}\n")
        f.write(f"More deviant     : {'timecond' if grand_t > grand_b else 'base'}\n")

    print(f"Saved to {OUT_DIR}/")
    print(f"  sd_bar.png, sd_per_sample.png, sd_perstep_curve.png, sd_scatter.png, sd_summary.txt")


if __name__ == "__main__":
    main()
