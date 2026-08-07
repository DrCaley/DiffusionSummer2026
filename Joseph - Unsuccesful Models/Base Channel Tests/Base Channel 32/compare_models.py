"""
compare_models.py
=================
Compare two trained Repaint models using RePaint (r=1) inference
across 50 seeds.  Reports per-seed RMSE and wall-clock time, then
averages for both models.

Usage (run from /root/DiffusionSummer2026):
    python3 Stride/compare_models.py \
        --pickle /root/model_pink_noise/data.pickle \
        --ckpt_a Stride/checkpoints_linear/best_model_linear.pt \
        --label_a "Stride-linear-ch32" \
        --ckpt_b Stride/checkpoints_rpdps/best_model_linear.pt \
        --label_b "RvDPS-linear-ch64" \
        --out_dir Stride/n_samples/outputs
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))           # workspace root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))  # dataset.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))              # local diffusion.py

import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint
from repaint_infer import biased_walk_path


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def repaint_r1(model, diffusion, x0_known, path_mask, land_mask,
               device="cpu", stride=10):
    """RePaint with r=1 (no resampling)."""
    H, W     = x0_known.shape[1:]
    x0_known = x0_known.unsqueeze(0).to(device)
    known_t  = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t   = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t  = 1.0 - land_t

    xt        = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    T         = diffusion.T
    timesteps = list(range(0, T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        xt_unknown = diffusion.p_sample_step(model, xt, t_int, t_prev_int)

        t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
        xt_known_noisy, _ = diffusion.q_sample(x0_known, t_prev_t)

        xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
        xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()  # (2, H, W)


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def load_model(ckpt_path, device, default_base_ch=64, default_time_dim=256,
               default_T=1000, noise_std_fallback=None):
    ckpt      = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch   = ckpt_args.get("base_ch",  default_base_ch)
    time_dim  = ckpt_args.get("time_dim", default_time_dim)
    T         = ckpt_args.get("T",        default_T)
    schedule  = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std", noise_std_fallback)

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    return model, T, schedule, noise_std, base_ch


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Compare two Repaint models with r=1.")
    p.add_argument("--pickle",     default="data.pickle")
    p.add_argument("--ckpt_a",     required=True, help="Checkpoint for model A.")
    p.add_argument("--label_a",    default="ModelA", help="Display name for model A.")
    p.add_argument("--ckpt_b",     required=True, help="Checkpoint for model B.")
    p.add_argument("--label_b",    default="ModelB", help="Display name for model B.")
    p.add_argument("--stride",     type=int, default=10,
                   help="Diffusion stride (default 10 → 100 steps for T=1000).")
    p.add_argument("--n_seeds",    type=int, default=50)
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--out_dir",    default="Stride/n_samples/outputs")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    # ── Data
    test_ds      = OceanCurrentDataset(args.pickle, split=2)
    train_ds     = OceanCurrentDataset(args.pickle, split=0)
    land_mask_np = test_ds.land_mask.numpy()
    ocean_mask   = ~land_mask_np
    noise_std_fallback = float(train_ds.data[:, :, ~train_ds.land_mask].std())

    # ── Seeds: 50 evenly-spaced indices across the test set
    n_test = len(test_ds)
    seeds  = [int(x) for x in np.linspace(0, n_test - 1, args.n_seeds, dtype=int)]

    # ── Load models
    model_a, T_a, sched_a, ns_a, ch_a = load_model(
        args.ckpt_a, device, noise_std_fallback=noise_std_fallback)
    model_b, T_b, sched_b, ns_b, ch_b = load_model(
        args.ckpt_b, device, noise_std_fallback=noise_std_fallback)

    if ns_a is None: ns_a = noise_std_fallback
    if ns_b is None: ns_b = noise_std_fallback

    diffusion_a = DDPM(T=T_a, beta_schedule=sched_a, device=device, noise_std=ns_a)
    diffusion_b = DDPM(T=T_b, beta_schedule=sched_b, device=device, noise_std=ns_b)

    steps_a = len(range(0, T_a, args.stride))
    steps_b = len(range(0, T_b, args.stride))

    print(f"Device   : {device}")
    print(f"N seeds  : {args.n_seeds}  |  stride={args.stride}  r=1")
    print(f"Model A  : {args.label_a}  base_ch={ch_a}  T={T_a}  sched={sched_a}  "
          f"steps={steps_a}  [{args.ckpt_a}]")
    print(f"Model B  : {args.label_b}  base_ch={ch_b}  T={T_b}  sched={sched_b}  "
          f"steps={steps_b}  [{args.ckpt_b}]")
    print(f"Out dir  : {args.out_dir}\n")

    rmse_a, rmse_b   = [], []
    time_a, time_b   = [], []
    rows             = []

    for i, seed in enumerate(seeds):
        x0_true   = test_ds[seed]
        true_np   = x0_true.numpy()
        path_mask = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        print(f"[{i+1:02d}/{args.n_seeds}]  seed={seed}", flush=True)

        # Model A
        t0   = time.perf_counter()
        pred = repaint_r1(model_a, diffusion_a, x0_obs, path_mask, land_mask_np,
                          device=device, stride=args.stride)
        ta   = time.perf_counter() - t0
        ra   = float(np.sqrt(np.mean((pred[:, ocean_mask] - true_np[:, ocean_mask]) ** 2)))
        rmse_a.append(ra); time_a.append(ta)
        print(f"  {args.label_a:<25} RMSE={ra:.4f}  t={ta:.1f}s", flush=True)

        # Model B
        t0   = time.perf_counter()
        pred = repaint_r1(model_b, diffusion_b, x0_obs, path_mask, land_mask_np,
                          device=device, stride=args.stride)
        tb   = time.perf_counter() - t0
        rb   = float(np.sqrt(np.mean((pred[:, ocean_mask] - true_np[:, ocean_mask]) ** 2)))
        rmse_b.append(rb); time_b.append(tb)
        print(f"  {args.label_b:<25} RMSE={rb:.4f}  t={tb:.1f}s", flush=True)

        rows.append((seed, ra, ta, rb, tb))

    # ── CSV
    csv_path = os.path.join(args.out_dir, "per_seed_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed",
                    f"{args.label_a}_RMSE", f"{args.label_a}_time_s",
                    f"{args.label_b}_RMSE", f"{args.label_b}_time_s"])
        w.writerows(rows)
    print(f"\nCSV saved : {csv_path}")

    # ── Summary
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Model comparison  —  RePaint r=1  stride={args.stride}\n")
        f.write(f"N seeds : {args.n_seeds}\n\n")
        header = f"{'Model':<26} {'Mean RMSE':>10} {'Std RMSE':>9} "
        header += f"{'Min':>8} {'Max':>8} {'Mean t(s)':>10}\n"
        f.write(header)
        f.write("-" * 75 + "\n")
        for label, rmses, times in [
            (args.label_a, rmse_a, time_a),
            (args.label_b, rmse_b, time_b),
        ]:
            f.write(f"{label:<26} {np.mean(rmses):>10.4f} {np.std(rmses):>9.4f} "
                    f"{np.min(rmses):>8.4f} {np.max(rmses):>8.4f} "
                    f"{np.mean(times):>10.2f}\n")
        f.write("\nPer-seed results:\n")
        f.write(f"  {'seed':>5}  {args.label_a+' RMSE':>20}  {'time':>8}  "
                f"{args.label_b+' RMSE':>20}  {'time':>8}\n")
        f.write("-" * 75 + "\n")
        for seed, ra, ta, rb, tb in rows:
            f.write(f"  {seed:5d}  {ra:>20.4f}  {ta:>8.2f}  {rb:>20.4f}  {tb:>8.2f}\n")
    print(f"Summary   : {summary_path}")

    # ── Console summary
    print("\n" + "=" * 55)
    print(f"{'Model':<26} {'Mean RMSE':>10}  {'Mean t(s)':>9}")
    print("-" * 55)
    print(f"{args.label_a:<26} {np.mean(rmse_a):>10.4f}  {np.mean(time_a):>9.2f}")
    print(f"{args.label_b:<26} {np.mean(rmse_b):>10.4f}  {np.mean(time_b):>9.2f}")
    print("=" * 55)


if __name__ == "__main__":
    main()
