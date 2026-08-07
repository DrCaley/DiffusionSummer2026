"""
infer_hourofday.py
====================
RePaint r=1 inference eval for the hour-of-day-only conditioned model
(checkpoints_hourofday/best_model_linear.pt, cond_dim=2 [sin_hr, cos_hr]).

Unlike the Stride Conditional models (1/2), this model has no native
known-pixel conditioning -- it only sees the global scalar hour-of-day via
additive timestep-embedding injection -- so it needs RePaint's known-pixel
resampling at inference to incorporate a robot path, same methodology as
infer_compare_zeroinit.py / infer_compare_3models.py, for numbers that are
methodologically consistent with the earlier tidal/calendar comparisons.

Usage (from /root/stjohn_tidal/):
    python -u infer_hourofday.py --checkpoint checkpoints_hourofday/best_model_linear.pt \
        --pickle data_hourofday.pickle --out_dir infer_hourofday --n_samples 50 --stride 10
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset       import OceanCurrentDataset
from repaint_model import Repaint
from diffusion     import DDPM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pickle",     default="data_hourofday.pickle")
    p.add_argument("--out_dir",    default="infer_hourofday")
    p.add_argument("--n_samples",  type=int, default=50)
    p.add_argument("--stride",     type=int, default=10)
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--label",      default="HourOfDay")
    return p.parse_args()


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


def compute_errors(pred, truth, ocean_mask, eps=1e-8):
    pu, pv = pred[0][ocean_mask],  pred[1][ocean_mask]
    tu, tv = truth[0][ocean_mask], truth[1][ocean_mask]

    rmse = float(np.sqrt(np.mean((pu - tu) ** 2 + (pv - tv) ** 2)))

    pred_mag = np.sqrt(pu ** 2 + pv ** 2)
    true_mag = np.sqrt(tu ** 2 + tv ** 2)
    mag_err  = float(np.mean(np.abs(pred_mag - true_mag)))

    dot = pu * tu + pv * tv
    cos = np.clip(dot / (pred_mag * true_mag + eps), -1.0, 1.0)
    angle_err_deg = float(np.degrees(np.mean(np.arccos(cos))))

    return rmse, mag_err, angle_err_deg


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    base_ch  = args.get("base_ch", 64)
    time_dim = args.get("time_dim", 256)
    cond_dim = args.get("cond_dim", 0)
    for k, v in ckpt["model"].items():
        if "cond_mlp.0.weight" in k:
            cond_dim = v.shape[1]
            break
    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim, cond_dim=cond_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    schedule  = ckpt.get("schedule", "linear")
    noise_std = float(ckpt.get("noise_std", 1.0))
    print(f"  cond_dim={cond_dim}  schedule={schedule}  noise_std={noise_std:.5f}  "
          f"epoch={ckpt.get('epoch','?')}  val_loss={ckpt.get('val_loss', float('nan')):.5f}")
    return model, schedule, noise_std


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Device: {device}")

    test_ds      = OceanCurrentDataset(args.pickle, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    ocean_mask   = ~land_mask_np
    n_test       = len(test_ds)
    print(f"Test samples: {n_test}  feat_names={test_ds.feat_names}")

    print("Loading model:")
    model, schedule, noise_std = load_model(args.checkpoint, device)
    diffusion = DDPM(T=1000, beta_schedule=schedule, device=device, noise_std=noise_std,
                     curl_div_weight=0.0)

    indices = np.linspace(0, n_test - 1, min(args.n_samples, n_test), dtype=int)

    rows = []
    rmses, mags, angs = [], [], []
    print(f"\nRunning: {len(indices)} samples (RePaint r=1, stride={args.stride})")
    print(f"  {'idx':>5}  {'rmse':>10}  {'mag_err':>10}  {'angle_err':>10}")
    print("  " + "-"*40)

    for run_i, idx in enumerate(indices):
        x0, cond = test_ds[int(idx)]
        x0_np = x0.numpy()
        path = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=int(idx))

        pred = repaint_r1(model, diffusion, x0, path, test_ds.land_mask,
                          cond=cond, device=device, stride=args.stride)
        rmse, mag_err, ang_err = compute_errors(pred, x0_np, ocean_mask)

        rmses.append(rmse); mags.append(mag_err); angs.append(ang_err)
        rows.append({"idx": int(idx), "rmse": rmse, "mag_err": mag_err, "angle_err_deg": ang_err})
        print(f"  {idx:>5}  {rmse:>10.5f}  {mag_err:>10.5f}  {ang_err:>10.2f}")

    mean_rmse = float(np.mean(rmses))
    mean_mag  = float(np.mean(mags))
    mean_ang  = float(np.mean(angs))
    print(f"\n{'='*50}")
    print(f"  {args.label}")
    print(f"  Mean RMSE   : {mean_rmse:.5f}")
    print(f"  Mean MagErr : {mean_mag:.5f}")
    print(f"  Mean AngErr : {mean_ang:.2f} deg")
    print(f"{'='*50}")

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(args.out_dir, "summary.txt"), "w") as f:
        f.write(f"{args.label}  (RePaint r=1, stride={args.stride}, path_steps={args.path_steps})\n")
        f.write(f"checkpoint: {args.checkpoint}\n")
        f.write(f"n_samples={len(indices)}\n\n")
        f.write(f"Mean RMSE   : {mean_rmse:.5f}\n")
        f.write(f"Mean MagErr : {mean_mag:.5f}\n")
        f.write(f"Mean AngErr : {mean_ang:.2f} deg\n")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, vals, title, ylabel in [
        (axes[0], rmses, "RMSE per sample", "RMSE"),
        (axes[1], mags,  "Magnitude error per sample", "|delta speed|"),
        (axes[2], angs,  "Angle error per sample", "degrees"),
    ]:
        ax.plot(vals, "o-", markersize=3)
        ax.axhline(float(np.mean(vals)), color="red", linestyle="--", label=f"mean={np.mean(vals):.4f}")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    fig.suptitle(args.label)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "per_sample.png"), dpi=150)
    plt.close()

    print(f"\nSaved to {args.out_dir}/")


if __name__ == "__main__":
    main()
