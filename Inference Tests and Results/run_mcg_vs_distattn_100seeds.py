"""
run_mcg_vs_distattn_100seeds.py
================================
MCG (manifold constrained gradient, Chung et al. 2022 DPS-gradient + hard
re-noised merge, z=0.04) guided inference with the unconditional "linear"
Repaint UNet, run over the SAME 100 (sample, seed) pairs used by
Conditioning/3_DistanceAwareAttention/batch_distattn_infer.py, so the two
methods are directly comparable:

    sample_idx = i        (validation split, i = 0..99)
    seed       = i * 7 + 1
    path       = biased_walk_path(land_mask, n_steps=150, seed=seed)
    RMSE       = rmse_combined = sqrt(mean over ocean of (u_err^2 + v_err^2))

(matches common/evaluation.py::run_batch exactly, which is what the DistAttn
run used -- see Conditioning/common/evaluation.py)

Model: unconditional linear-beta Repaint UNet, checkpoint
best_model_linear.pt. No architectural conditioning -- observations are
injected purely through MCG guidance during sampling (DPS gradient of the
known-region reconstruction loss, plus hard re-noised merge of the known
region each step).

Usage (run from Repaint_vs_DPS/ on the remote, where dataset.py / diffusion.py
/ repaint_model.py / repaint_infer.py already live):
    python3 run_mcg_vs_distattn_100seeds.py \
        --pickle /workspace/DiffusionSummer2026/data.pickle \
        --checkpoint checkpoints_linear/best_model_linear.pt \
        --out_dir results/mcg_z0.04_vs_distattn_100seeds \
        --n_runs 100
"""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)  # dataset.py / diffusion.py / repaint_model.py / repaint_infer.py

import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint
from repaint_infer import biased_walk_path


def rmse_combined(pred_np, true_np, land_mask):
    err = np.sqrt((pred_np[0] - true_np[0]) ** 2 + (pred_np[1] - true_np[1]) ** 2)
    return float(np.sqrt(np.mean(err[~land_mask] ** 2)))


def mcg_infer(model, diffusion, x0_known, path_mask, land_mask,
              device="cpu", stride=10, step_size=0.04, seed=0):
    """DPS-gradient + hard-renoise-merge MCG sampler (verbatim recipe from
    run_linear_vs_stream_mcg_100seeds.py::mcg_infer_a)."""
    H, W = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t  = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t = 1.0 - land_t

    torch.manual_seed(seed)
    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        xt_in = xt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        pred_noise = model(xt_in, t_vec)
        ab = diffusion.alpha_bar[t_int]
        x0_hat = (xt_in - (1.0 - ab).sqrt() * pred_noise) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        residual = known_t * (x0_hat - x0_known_t)
        norm_sq = (residual ** 2).sum()
        grad = torch.autograd.grad(norm_sq, xt_in)[0]

        with torch.no_grad():
            xt_unknown = diffusion.p_sample_step(model, xt_in.detach(), t_int, t_prev_int)
            norm = norm_sq.sqrt().item() + 1e-8
            xt_unknown = xt_unknown - (step_size / norm) * grad.detach()

            t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
            xt_known_noisy, _ = diffusion.q_sample(x0_known_t, t_prev_t)
            xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
            xt = xt * ocean_t

    return xt.squeeze(0).detach().cpu().numpy()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="/workspace/DiffusionSummer2026/data.pickle")
    p.add_argument("--checkpoint", default=os.path.join(SCRIPT_DIR, "checkpoints_linear", "best_model_linear.pt"))
    p.add_argument("--z", type=float, default=0.04, help="MCG step size (zeta)")
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--n_runs", type=int, default=100)
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.out_dir is None:
        args.out_dir = os.path.join(SCRIPT_DIR, "results", "mcg_z0.04_vs_distattn_100seeds")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"z (MCG)    : {args.z}")
    print(f"Out dir    : {args.out_dir}", flush=True)

    # Validation split -- same split DistAttn's batch_distattn_infer.py used
    val_ds = OceanCurrentDataset(args.pickle, split=1)
    land_mask = val_ds.land_mask.numpy()

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch = ckpt_args.get("base_ch", 64)
    time_dim = ckpt_args.get("time_dim", 256)
    T = ckpt_args.get("T", 1000)
    schedule = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std")
    if noise_std is None:
        train_ds = OceanCurrentDataset(args.pickle, split=0)
        noise_std = float(train_ds.data[:, :, ~train_ds.land_mask].std())

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    diffusion = DDPM(T=T, beta_schedule=schedule, device=device, noise_std=noise_std)
    print(f"Loaded checkpoint (epoch {ckpt.get('epoch', '?')}), T={T}, schedule={schedule}, "
          f"noise_std={noise_std:.5f}, n_val={len(val_ds)}")

    rmse_list = []
    log_path = os.path.join(args.out_dir, "mcg_vs_distattn.log")
    log_f = open(log_path, "w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")

    for i in range(args.n_runs):
        sample_idx = i
        seed = i * 7 + 1

        x0_true = val_ds[sample_idx]
        true_np = np.stack([x0_true[0].numpy(), x0_true[1].numpy()])
        path_mask = biased_walk_path(land_mask, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        pred_np = mcg_infer(model, diffusion, x0_obs, path_mask, land_mask,
                            device=device, stride=args.stride, step_size=args.z, seed=seed)

        rmse = rmse_combined(pred_np, true_np, land_mask)
        rmse_list.append(rmse)
        log(f"[Run {i + 1}/{args.n_runs}]  val sample={sample_idx}, seed={seed}  RMSE={rmse:.4f}")

    log(f"\nAll done.")
    log(f"RMSE per run : {[f'{r:.4f}' for r in rmse_list]}")
    log(f"Mean RMSE    : {np.mean(rmse_list):.4f}   Std: {np.std(rmse_list):.4f}")
    log_f.close()

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w") as f:
        f.write("run,sample_idx,seed,rmse\n")
        for i, r in enumerate(rmse_list):
            f.write(f"{i + 1},{i},{i * 7 + 1},{r:.6f}\n")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
