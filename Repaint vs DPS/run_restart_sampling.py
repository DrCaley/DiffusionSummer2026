"""
run_restart_sampling.py
========================
Restart Sampling (Xu, Liu, Lai, Farimani, Bengio 2023, NeurIPS,
"Restart Sampling for Improving Generative Processes") applied to the
existing unconditional UNet DDPM checkpoint. Pure inference-time technique —
no training involved, unlike Palette/Consistency/Flow-Matching.

Idea: a deterministic ODE sampler (DDIM, eta=0) has low discretization error
but no mechanism to correct mistakes made earlier in the trajectory. A fully
stochastic sampler (ancestral DDPM) can self-correct via injected noise but
has higher variance/discretization error. Restart gets both: run the
deterministic solver for most of the trajectory, but inside a designated
noise-level interval [t_min, t_max], repeatedly (K times) re-noise back up to
t_max and re-run the deterministic solver back down to t_min before
continuing — the repeated forward/backward "shuttling" lets the sampler
correct errors the same way added SDE noise does, without paying the full
per-step stochasticity cost everywhere.

Schedule (all steps below use the same strided timestep grid used elsewhere
in this project):
  Phase A: deterministic DDIM descent from T-1 down to t_max
  Phase B: repeat K times — deterministic DDIM descent t_max -> t_min, then
           (except after the last repeat) re-noise back up t_min -> t_max
           via diffusion.q_sample_from_prev (already used for RePaint's
           resampling loop, exactly the operation Restart needs here)
  Phase C: deterministic DDIM descent from t_min down to 0

The known path cells are hard-merged with the (re-noised) true observation
at every step in every phase, same convention as every other method in this
folder (RePaint/DPS/DDNM/MCG/DiffPIR/CoPaint).

Usage:
    python3 run_restart_sampling.py --pickle data.pickle --checkpoint ckpt.pt \\
        --T 1000 --stride 10 --t_min 100 --t_max 300 --K 2 --n_seeds 20
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint
from repaint_infer import biased_walk_path

SEEDS = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63,
         70, 77, 84, 91, 98, 105, 112, 119, 126, 133]


@torch.no_grad()
def _ddim_descend(model, diffusion, xt, steps_desc, x0_known_t, known_t, ocean_t, device):
    """Deterministic (eta=0) DDIM descent through a given descending list of
    timesteps, with a hard known-cell merge at every step."""
    for i in range(len(steps_desc) - 1):
        t_int      = steps_desc[i]
        t_prev_int = steps_desc[i + 1]

        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)
        eps_hat = model(xt, t_vec)
        ab      = diffusion.alpha_bar[t_int]
        ab_prev = diffusion.alpha_bar[t_prev_int] if t_prev_int > 0 else torch.tensor(1.0, device=device)

        x0_hat = (xt - (1.0 - ab).sqrt() * eps_hat) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
        xt_known_noisy, _ = diffusion.q_sample(x0_known_t, t_prev_t)

        if t_prev_int == 0:
            xt = known_t * xt_known_noisy + (1.0 - known_t) * x0_hat
            xt = xt * ocean_t
            continue

        eps_coeff = (1.0 - ab_prev).sqrt()          # eta = 0
        x_unknown = ab_prev.sqrt() * x0_hat + eps_coeff * eps_hat

        xt = known_t * xt_known_noisy + (1.0 - known_t) * x_unknown
        xt = xt * ocean_t
    return xt


@torch.no_grad()
def restart_infer(model, diffusion, x0_known, path_mask, land_mask,
                  device="cpu", stride=10, t_min=100, t_max=300, K=2):
    H, W       = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t    = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t     = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t    = 1.0 - land_t

    full_steps = list(range(0, diffusion.T, stride))   # ascending: [0, stride, ..., <T]
    if full_steps[-1] != diffusion.T - 1:
        full_steps.append(diffusion.T - 1)
    full_desc = list(reversed(full_steps))              # descending: [T-1, ..., stride, 0]

    # nearest available anchors to the requested t_min / t_max
    t_max_anchor = min(full_steps, key=lambda s: abs(s - t_max))
    t_min_anchor = min([s for s in full_steps if s < t_max_anchor], key=lambda s: abs(s - t_min))

    phase_a = [s for s in full_desc if s >= t_max_anchor]                      # T-1 .. t_max
    phase_b = [s for s in full_desc if t_min_anchor <= s <= t_max_anchor]      # t_max .. t_min
    phase_c = [s for s in full_desc if s <= t_min_anchor]                     # t_min .. 0

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t

    # Phase A
    xt = _ddim_descend(model, diffusion, xt, phase_a, x0_known_t, known_t, ocean_t, device)

    # Phase B — K restart bursts
    for k in range(K):
        xt = _ddim_descend(model, diffusion, xt, phase_b, x0_known_t, known_t, ocean_t, device)
        if k < K - 1:
            xt = diffusion.q_sample_from_prev(xt, t_max_anchor, t_min_anchor)
            xt = xt * ocean_t

    # Phase C
    xt = _ddim_descend(model, diffusion, xt, phase_c, x0_known_t, known_t, ocean_t, device)

    return xt.squeeze(0).cpu().numpy()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",     required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T",          type=int, default=1000)
    p.add_argument("--stride",     type=int, default=10)
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--t_min",      type=int, default=100)
    p.add_argument("--t_max",      type=int, default=300)
    p.add_argument("--K",          type=int, default=2)
    p.add_argument("--base_ch",    type=int, default=64)
    p.add_argument("--time_dim",   type=int, default=256)
    p.add_argument("--n_seeds",    type=int, default=None)
    p.add_argument("--out_dir",    default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.out_dir is None:
        args.out_dir = os.path.join(script_dir, "results",
                                    f"restart_T{args.T}_s{args.stride}_tmin{args.t_min}_tmax{args.t_max}_K{args.K}")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"T/stride   : {args.T}/{args.stride}   restart interval [{args.t_min},{args.t_max}]  K={args.K}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Output dir : {args.out_dir}", flush=True)

    test_ds      = OceanCurrentDataset(args.pickle, split=2)
    train_ds     = OceanCurrentDataset(args.pickle, split=0)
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

    noise_std = ckpt.get("noise_std", None)
    if noise_std is None:
        noise_std = float(train_ds.data[:, :, ~train_ds.land_mask].std())

    diffusion = DDPM(T=args.T, beta_schedule=schedule, device=device, noise_std=noise_std)

    print(f"Loaded     : epoch {ckpt.get('epoch','?')}  schedule={schedule}  "
          f"noise_std={noise_std:.5f}\n", flush=True)

    seeds   = SEEDS[:args.n_seeds] if args.n_seeds is not None else SEEDS
    n_total = len(seeds)

    rmses, times, rows = [], [], []
    for run_i, seed in enumerate(seeds):
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        t0 = time.perf_counter()
        pred = restart_infer(model, diffusion, x0_obs, path_mask, land_mask_np,
                             device=device, stride=args.stride,
                             t_min=args.t_min, t_max=args.t_max, K=args.K)
        elapsed = time.perf_counter() - t0

        rmse = float(np.sqrt(np.mean((pred[:, ocean_mask] - true_np[:, ocean_mask])**2)))
        rmses.append(rmse); times.append(elapsed)
        rows.append((seed, sample_idx, rmse, elapsed))
        print(f"[{run_i+1:02d}/{n_total:02d}] seed={seed:4d}  RMSE={rmse:.4f}  t={elapsed:.1f}s", flush=True)

    mean_rmse, std_rmse, mean_time = float(np.mean(rmses)), float(np.std(rmses)), float(np.mean(times))

    csv_path = os.path.join(args.out_dir, "results_restart.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "test_idx", "restart_rmse", "restart_time"])
        w.writerows(rows)

    summary_path = os.path.join(args.out_dir, "summary_restart.txt")
    with open(summary_path, "w") as f:
        f.write(f"Restart Sampling  —  T={args.T} stride={args.stride}  "
                f"interval=[{args.t_min},{args.t_max}]  K={args.K}\n")
        f.write(f"Checkpoint : {args.checkpoint}\n")
        f.write(f"N seeds    : {n_total}\n\n")
        f.write(f"Mean RMSE  : {mean_rmse:.4f}   Std: {std_rmse:.4f}\n")
        f.write(f"Min/Max    : {min(rmses):.4f} / {max(rmses):.4f}\n")
        f.write(f"Mean Time  : {mean_time:.2f}s\n\n")
        f.write(f"{'Seed':>6}  {'idx':>5}  {'RMSE':>9}  {'Time(s)':>9}\n")
        f.write("-" * 40 + "\n")
        for seed, idx, rmse, t in rows:
            f.write(f"{seed:6d}  {idx:5d}  {rmse:9.4f}  {t:9.2f}\n")

    print(f"\nMean RMSE: {mean_rmse:.4f}  Std: {std_rmse:.4f}  Mean time: {mean_time:.2f}s")
    print(f"CSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")


if __name__ == "__main__":
    main()
