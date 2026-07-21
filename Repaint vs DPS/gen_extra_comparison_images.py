"""
gen_extra_comparison_images.py
================================
Generates additional per-seed comparison images (Ground Truth | MCG | DPS |
DDIM+DPS e1, + Robot Path | Error maps) for a handful of seeds from the same
100-seed 3-methods benchmark, without rerunning the full sweep.

Usage:
    python gen_extra_comparison_images.py \\
        --pickle /root/ocean_ddpm/data_local.pickle \\
        --checkpoint /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \\
        --seeds 70 210 420 630 \\
        --T 1000 --stride 10 \\
        --out_dir results/3methods_100seeds_T1000_s10
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from dataset import OceanCurrentDataset
from diffusion import DDPM
from repaint_model import Repaint
from repaint_infer import biased_walk_path

from run_3methods_100seeds import (
    mcg_infer, dps_infer, ddim_dps_infer, compute_metrics, save_comparison, METHODS
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",     required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seeds",      type=int, nargs="+", required=True)
    p.add_argument("--T",          type=int, default=1000)
    p.add_argument("--stride",     type=int, default=10)
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--base_ch",    type=int, default=64)
    p.add_argument("--time_dim",   type=int, default=256)
    p.add_argument("--step_size",  type=float, default=0.04)
    p.add_argument("--out_dir",    required=True)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    test_ds      = OceanCurrentDataset(args.pickle, split=2)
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

    noise_std = ckpt.get("noise_std", 1.0)
    diffusion = DDPM(T=args.T, beta_schedule=schedule, device=device, noise_std=noise_std)
    ckpt_name = os.path.basename(args.checkpoint)

    print(f"Device: {device}  seeds={args.seeds}")

    for seed in args.seeds:
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        print(f"\nseed={seed}  test_idx={sample_idx}")
        preds = []
        rmses = []
        for name, fn, kwargs in [
            ("MCG z=0.04",         mcg_infer,      dict(step_size=args.step_size)),
            ("DPS z=0.04",         dps_infer,      dict(step_size=args.step_size)),
            ("DDIM+DPS e1 z=0.04", ddim_dps_infer, dict(eta=1.0, step_size=args.step_size)),
        ]:
            pred = fn(model, diffusion, x0_obs, path_mask, land_mask_np,
                      device=device, stride=args.stride, **kwargs)
            rmse, mag_rmse, angle_deg = compute_metrics(pred, true_np, ocean_mask)
            preds.append(pred)
            rmses.append(rmse)
            print(f"  {name:<20}: RMSE={rmse:.4f}  MagErr={mag_rmse:.4f}  AngleErr={angle_deg:.1f}deg")

        img_path = os.path.join(args.out_dir, f"seed{seed:03d}_comparison.png")
        save_comparison(true_np, preds, land_mask_np, path_mask, seed, sample_idx,
                        rmses, ckpt_name, args.T, args.stride, img_path)
        print(f"  Saved -> {img_path}")


if __name__ == "__main__":
    main()
