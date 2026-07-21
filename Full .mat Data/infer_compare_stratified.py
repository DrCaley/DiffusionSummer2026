"""
infer_compare_stratified.py
=============================
Fair, same-split comparison: unconditioned Base vs zero-init calendar
TimeCond, BOTH trained on data_calendar_stratified.pickle (the blocked,
stratified 70/15/15 split -- weekly chunks shuffled across train/val/test
so every split spans the full calendar range, fixing the norm_days OOD
problem the original chronological split had). Both models are evaluated
on the SAME stratified test split, so there's no train/test leakage
asymmetry between them.

Same RePaint r=1 methodology as the other infer_compare_*.py scripts
(stride=10, path_steps=150), N_SAMPLES x N_SEEDS.

Usage (from /root/stjohn_tidal/):
    python -u infer_compare_stratified.py
"""

import csv
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/root/stjohn_tidal")

from dataset       import OceanCurrentDataset
from repaint_model import Repaint
from diffusion     import DDPM

# ── Config ─────────────────────────────────────────────────────────────────
PICKLE       = "/root/stjohn_tidal/data_calendar_stratified.pickle"
CKPT_BASE    = "/root/stjohn_tidal/checkpoints_stratified_base/best_model_linear.pt"
CKPT_TC_ZERO = "/root/stjohn_tidal/checkpoints_calendar_stratified_zeroinit/best_model_linear.pt"
OUT_DIR      = "/root/stjohn_tidal/infer_compare_stratified"
N_SAMPLES    = 50
N_SEEDS      = 3
STRIDE       = 10
PATH_STEPS   = 150
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_KEYS   = ["base", "tc_zero"]
MODEL_LABELS = {"base": "StratifiedBase", "tc_zero": "StratifiedTimeCondZeroInit"}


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


def load_model(ckpt_path, device, label=""):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    base_ch   = a.get("base_ch", 64)
    time_dim  = a.get("time_dim", 256)
    T         = a.get("T", 1000)
    schedule  = ckpt.get("schedule", "linear")
    noise_std = float(ckpt.get("noise_std", 1.0))
    cond_dim  = a.get("cond_dim", 0)
    for k, v in ckpt["model"].items():
        if "cond_mlp.0.weight" in k:
            cond_dim = v.shape[1]
            break
    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim,
                    cond_dim=cond_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  {label}: cond_dim={cond_dim}, schedule={schedule}, "
          f"T={T}, noise_std={noise_std:.5f}")
    return model, T, schedule, noise_std, cond_dim


@torch.no_grad()
def repaint_r1(model, diffusion, x0, path_mask, land_mask_tensor,
               cond=None, device="cpu", stride=10):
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
        B = xt.shape[0]
        t_tensor = torch.full((B,), t_int, device=device, dtype=torch.long)

        pred_noise = model(xt, t_tensor, cond_dev) if cond_dev is not None \
                     else model(xt, t_tensor)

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

        t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
        xt_known_noisy, _ = diffusion.q_sample(x0_dev, t_prev_t)
        xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
        xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


def ocean_rmse(pred, gt, land_mask_np):
    ocean = ~land_mask_np
    return float(np.sqrt(((pred[:, ocean] - gt[:, ocean]) ** 2).mean()))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Device  : {DEVICE}")
    print(f"Output  : {OUT_DIR}\n")

    print(f"Loading test split from {PICKLE} ...")
    test_ds      = OceanCurrentDataset(PICKLE, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    print(f"  Test samples : {len(test_ds)}")

    print("\nLoading models:")
    model_base,    T_b, s_b, ns_b, cd_b = load_model(CKPT_BASE,    DEVICE, "StratifiedBase")
    model_tc_zero, T_z, s_z, ns_z, cd_z = load_model(CKPT_TC_ZERO, DEVICE, "StratifiedTimeCondZeroInit")
    assert cd_b == 0, f"expected unconditioned base, got cond_dim={cd_b}"
    assert cd_z == 5, f"expected 5-dim calendar cond, got cond_dim={cd_z}"

    ddpm_base    = DDPM(T=T_b, beta_schedule=s_b, device=DEVICE, noise_std=ns_b, curl_div_weight=0.0)
    ddpm_tc_zero = DDPM(T=T_z, beta_schedule=s_z, device=DEVICE, noise_std=ns_z, curl_div_weight=0.0)

    indices = np.linspace(0, len(test_ds) - 1, min(N_SAMPLES, len(test_ds)), dtype=int)

    csv_rows = []
    rmse_all = {k: [] for k in MODEL_KEYS}

    print(f"\nRunning: {len(indices)} samples x {N_SEEDS} seeds (stride={STRIDE})")
    print(f"  {'idx':>5}  {'base':>10}  {'tc_zero':>10}")
    print("  " + "-"*32)

    for si, idx in enumerate(indices):
        x0, cal_feat = test_ds[idx]
        x0_np = x0.numpy()

        runs = {k: [] for k in MODEL_KEYS}

        for seed in range(N_SEEDS):
            path = biased_walk_path(land_mask_np, n_steps=PATH_STEPS,
                                    seed=seed * 100 + si)

            pred_base    = repaint_r1(model_base,    ddpm_base,    x0, path,
                                      test_ds.land_mask, cond=None,
                                      device=DEVICE, stride=STRIDE)
            pred_tc_zero = repaint_r1(model_tc_zero, ddpm_tc_zero, x0, path,
                                      test_ds.land_mask, cond=cal_feat,
                                      device=DEVICE, stride=STRIDE)

            r_base    = ocean_rmse(pred_base,    x0_np, land_mask_np)
            r_tc_zero = ocean_rmse(pred_tc_zero, x0_np, land_mask_np)

            runs["base"].append(r_base)
            runs["tc_zero"].append(r_tc_zero)
            csv_rows.append({"sample_idx": int(idx), "seed": seed,
                             "rmse_base": r_base, "rmse_tc_zero": r_tc_zero})

        avg = {k: float(np.mean(v)) for k, v in runs.items()}
        for k in rmse_all:
            rmse_all[k].append(avg[k])

        print(f"  {idx:>5}  {avg['base']:>10.5f}  {avg['tc_zero']:>10.5f}")

    means = {k: float(np.mean(v)) for k, v in rmse_all.items()}
    print(f"\n{'='*50}")
    for k in MODEL_KEYS:
        print(f"  Mean RMSE — {MODEL_LABELS[k]:<28}: {means[k]:.5f}")
    ranked = sorted(means, key=means.get)
    ranking_str = " < ".join(f"{MODEL_LABELS[r]}({means[r]:.5f})" for r in ranked)
    print(f"  Ranking: {ranking_str}")
    pct = (means["base"] - means["tc_zero"]) / means["base"] * 100.0
    print(f"  TimeCondZeroInit vs Base: {pct:+.1f}% ({'better' if pct>0 else 'worse'})")
    print(f"{'='*50}")

    csv_path = os.path.join(OUT_DIR, "rmse_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    labels = [MODEL_LABELS[k] for k in MODEL_KEYS]
    vals   = [means[k] for k in MODEL_KEYS]
    colors = ["steelblue", "crimson"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, vals, color=colors, edgecolor="black")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + max(vals)*0.005,
                f"{val:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean RMSE (ocean pixels)")
    ax.set_title(f"RePaint r=1, stratified split  |  {len(indices)} samples x {N_SEEDS} seeds")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "rmse_bar.png"), dpi=150)
    plt.close()

    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
