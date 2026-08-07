"""
infer_fno_warmstart_diffusion.py
==================================
Option B: warm-started / few-step diffusion (SDEdit-style).

Instead of starting reverse diffusion from pure noise at t=T (what every
other DDPM/RePaint/DPS script in this project does), start from a
deterministic first-guess:

    x0_guess = FNOHetero(x0_obs, path_mask, ocean_mask).mean

(the heteroscedastic single-shot regressor, already trained end-to-end for
exactly this masked-reconstruction task — RMSE ~0.06, better than any
diffusion-based method tried so far). Diffuse x0_guess forward only partway,
to a small t0 << T, using the pixel-space FNO-DDPM's own schedule:

    x_t0 = q_sample(x0_guess, t0)

then run the reverse process for just those t0 steps back to 0, using the
trained FNO-DDPM as the denoiser. Known path pixels are re-merged
(RePaint-style, using the TRUE observed values, not the guess) at every
step, so they stay locked to ground truth; only the unknown/interpolated
region is genuinely diffused.

t0 is a direct dial: t0=0 recovers x0_guess exactly (the deterministic
floor); larger t0 trades fidelity for diversity. This script sweeps several
t0 values and, at each, draws multiple runs per seed to report both the
accuracy cost and the run-to-run spread — directly comparable to
infer_fno_hetero_compare.py's format.

Usage:
    python3 infer_fno_warmstart_diffusion.py \\
        --pickle /root/ocean_ddpm/data_local.pickle \\
        --hetero_checkpoint /root/NeuralOperator/checkpoints_fno_hetero/best_fno_hetero.pt \\
        --ddpm_checkpoint /root/NeuralOperator/checkpoints_fno_ddpm/best_fno_ddpm_linear.pt \\
        --out_dir /root/NeuralOperator/results/warmstart_T_20seeds \\
        --n_seeds 20 --n_runs 10 --t0_values 20 50 100 200 400 --stride 5
"""

import argparse
import csv
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _find_diffusion_dir(explicit=None):
    candidates = [explicit] if explicit else []
    candidates += [
        os.path.join(_SCRIPT_DIR, "..", "Repaint vs DPS"),
        os.path.join(_SCRIPT_DIR, "..", "Repaint_vs_DPS"),
        "/root/Repaint_vs_DPS",
    ]
    for d in candidates:
        if not d:
            continue
        d = os.path.abspath(d)
        if os.path.isfile(os.path.join(d, "diffusion.py")):
            return d
    raise RuntimeError(f"Cannot find diffusion.py — tried: {candidates}")


SEEDS = list(range(0, 700, 7))


@torch.no_grad()
def warmstart_repaint(model, diffusion, x0_guess, x0_known_true, path_mask_t, ocean_mask_t,
                      t0, stride, device):
    """
    x0_guess, x0_known_true: (1, 2, H, W)
    path_mask_t, ocean_mask_t: (1, 1, H, W) float
    Returns (1, 2, H, W).
    """
    t0_tensor = torch.full((1,), t0, device=device, dtype=torch.long)
    xt, _ = diffusion.q_sample(x0_guess, t0_tensor)
    xt = xt * ocean_mask_t

    timesteps = list(range(0, t0 + 1, stride))
    if timesteps[-1] != t0:
        timesteps.append(t0)

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        xt_unknown = diffusion.p_sample_step(model, xt, t_int, t_prev_int)
        t_prev = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
        xt_known, _ = diffusion.q_sample(x0_known_true, t_prev)
        xt = (path_mask_t * xt_known + (1 - path_mask_t) * xt_unknown) * ocean_mask_t

    return xt


def compute_errors(pred, truth, ocean_mask, eps=1e-8):
    pu, pv = pred[0][ocean_mask],  pred[1][ocean_mask]
    tu, tv = truth[0][ocean_mask], truth[1][ocean_mask]
    rmse = float(np.sqrt(np.mean((pu - tu)**2 + (pv - tv)**2)))
    pm, tm = np.sqrt(pu**2 + pv**2), np.sqrt(tu**2 + tv**2)
    mag_err = float(np.mean(np.abs(pm - tm)))
    cos = np.clip((pu*tu + pv*tv) / (pm*tm + eps), -1, 1)
    ang_err = float(np.degrees(np.mean(np.arccos(cos))))
    return rmse, mag_err, ang_err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",            default="/root/ocean_ddpm/data_local.pickle")
    p.add_argument("--hetero_checkpoint", required=True)
    p.add_argument("--ddpm_checkpoint",   required=True)
    p.add_argument("--diffusion_dir",     default=None)
    p.add_argument("--out_dir",           default="warmstart_diffusion")
    p.add_argument("--n_seeds",           type=int, default=20)
    p.add_argument("--n_runs",            type=int, default=10)
    p.add_argument("--t0_values",         type=int, nargs="+", default=[20, 50, 100, 200, 400])
    p.add_argument("--stride",            type=int, default=5)
    p.add_argument("--path_steps",        type=int, default=150)
    args = p.parse_args()

    diff_dir = _find_diffusion_dir(args.diffusion_dir)
    sys.path.insert(0, diff_dir)
    print(f"Using dataset/diffusion helpers from: {diff_dir}")

    from dataset           import OceanCurrentDataset
    from diffusion         import DDPM
    from repaint_infer      import biased_walk_path
    from model_fno_ddpm     import FNO2dDDPM
    from model_fno_hetero   import FNOHetero, build_input

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ---- Load FNOHetero (deterministic guess generator) ----
    het_ckpt = torch.load(args.hetero_checkpoint, map_location="cpu", weights_only=False)
    het_args = het_ckpt.get("args", {})
    hetero = FNOHetero(
        in_ch=4, out_ch=2, width=het_args.get("width", 64),
        modes1=het_args.get("modes1", 16), modes2=het_args.get("modes2", 16),
        n_layers=het_args.get("n_layers", 4),
    ).to(device)
    hetero.load_state_dict(het_ckpt["model"])
    hetero.eval()
    print(f"Loaded FNOHetero (epoch {het_ckpt.get('epoch','?')}, "
          f"val_mean_rmse={het_ckpt.get('val_mean_rmse', float('nan')):.5f})")

    # ---- Load pixel-space FNO-DDPM (denoiser) ----
    ddpm_ckpt = torch.load(args.ddpm_checkpoint, map_location="cpu", weights_only=False)
    ddpm_args = ddpm_ckpt.get("args", {})
    model = FNO2dDDPM(
        in_ch=2, width=ddpm_args.get("width", 64), modes1=ddpm_args.get("modes1", 16),
        modes2=ddpm_args.get("modes2", 16), time_dim=ddpm_args.get("time_dim", 256),
        n_layers=ddpm_args.get("n_layers", 4),
    ).to(device)
    model.load_state_dict(ddpm_ckpt["model"])
    model.eval()
    schedule  = ddpm_ckpt.get("schedule", "linear")
    noise_std = ddpm_ckpt.get("noise_std", 1.0)
    T = ddpm_ckpt.get("args", {}).get("T", 1000)
    print(f"Loaded FNO-DDPM (epoch {ddpm_ckpt.get('epoch','?')}, schedule={schedule}, "
          f"noise_std={noise_std:.5f}, T={T})")

    diffusion = DDPM(T=T, beta_schedule=schedule, device=device, noise_std=noise_std)

    test_ds    = OceanCurrentDataset(args.pickle, split=2)
    land_mask  = test_ds.land_mask.numpy()
    ocean_mask = ~land_mask
    ocean_t    = torch.from_numpy(ocean_mask).float()[None, None].to(device)
    n_test     = len(test_ds)

    seeds   = SEEDS[:args.n_seeds]
    n_total = len(seeds)
    print(f"Seeds ({n_total}) x t0={args.t0_values} x {args.n_runs} runs each\n", flush=True)

    rows = []
    # aggregates keyed by t0
    guess_rmses = []  # per-seed, same for all t0 (the deterministic floor)
    per_t0 = {t0: {"rmse_mean": [], "rmse_std": [], "ang_mean": [], "ang_std": []} for t0 in args.t0_values}

    with torch.no_grad():
        for run_i, seed in enumerate(seeds):
            sample_idx = seed % n_test
            x0_true    = test_ds[sample_idx]
            true_np    = x0_true.numpy()
            path_mask  = biased_walk_path(land_mask, n_steps=args.path_steps, seed=seed)
            path_t     = torch.from_numpy(path_mask).float()[None, None].to(device)
            x0_true_t  = x0_true.unsqueeze(0).to(device)
            x0_obs     = x0_true_t * path_t

            inp = build_input(x0_obs, path_t, ocean_t)
            x0_guess, _ = hetero(inp)
            x0_guess = x0_guess * ocean_t

            guess_np = x0_guess.squeeze(0).cpu().numpy()
            rmse_g, mag_g, ang_g = compute_errors(guess_np, true_np, ocean_mask)
            guess_rmses.append(rmse_g)

            row = [seed, sample_idx, rmse_g, mag_g, ang_g]
            print(f"[{run_i+1:02d}/{n_total:02d}] seed={seed:4d}  guess: rmse={rmse_g:.4f}  "
                  f"mag={mag_g:.4f}  ang={ang_g:5.1f}°", flush=True)

            for t0 in args.t0_values:
                rmses, angs = [], []
                for k in range(args.n_runs):
                    xt_final = warmstart_repaint(
                        model, diffusion, x0_guess, x0_true_t, path_t, ocean_t,
                        t0=t0, stride=args.stride, device=device,
                    )
                    pred_np = xt_final.squeeze(0).cpu().numpy()
                    r_, m_, a_ = compute_errors(pred_np, true_np, ocean_mask)
                    rmses.append(r_); angs.append(a_)
                rmse_mean, rmse_std = float(np.mean(rmses)), float(np.std(rmses))
                ang_mean,  ang_std  = float(np.mean(angs)),  float(np.std(angs))
                per_t0[t0]["rmse_mean"].append(rmse_mean)
                per_t0[t0]["rmse_std"].append(rmse_std)
                per_t0[t0]["ang_mean"].append(ang_mean)
                per_t0[t0]["ang_std"].append(ang_std)
                row += [rmse_mean, rmse_std, ang_mean, ang_std]
                print(f"    t0={t0:4d}: rmse={rmse_mean:.4f}±{rmse_std:.4f}  "
                      f"ang={ang_mean:5.1f}±{ang_std:.1f}°", flush=True)

            rows.append(row)

    # ── CSV
    csv_path = os.path.join(args.out_dir, "results.csv")
    header = ["seed", "test_idx", "guess_rmse", "guess_mag_err", "guess_angle_err_deg"]
    for t0 in args.t0_values:
        header += [f"t0_{t0}_rmse_mean", f"t0_{t0}_rmse_std", f"t0_{t0}_ang_mean", f"t0_{t0}_ang_std"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # ── Summary
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("Warm-started / few-step diffusion (SDEdit-style)\n")
        f.write(f"Hetero checkpoint : {args.hetero_checkpoint}\n")
        f.write(f"DDPM checkpoint   : {args.ddpm_checkpoint}\n")
        f.write(f"N seeds           : {n_total}\n")
        f.write(f"N runs/t0         : {args.n_runs}\n")
        f.write(f"Stride            : {args.stride}\n\n")
        f.write(f"Deterministic guess (t0=0, FNOHetero mean): RMSE={np.mean(guess_rmses):.4f}\n\n")
        f.write(f"{'t0':>6} {'Mean RMSE':>10} {'Avg run std':>12} {'RMSE inflation':>15} "
                f"{'Mean AngErr':>12} {'Avg ang std':>12}\n")
        f.write("-" * 72 + "\n")
        for t0 in args.t0_values:
            d = per_t0[t0]
            mean_rmse = np.mean(d["rmse_mean"])
            avg_std   = np.mean(d["rmse_std"])
            inflation = mean_rmse - np.mean(guess_rmses)
            mean_ang  = np.mean(d["ang_mean"])
            avg_ang_std = np.mean(d["ang_std"])
            f.write(f"{t0:>6} {mean_rmse:>10.4f} {avg_std:>12.4f} {inflation:>+15.4f} "
                    f"{mean_ang:>12.2f} {avg_ang_std:>12.2f}\n")

    print(f"\nCSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")

    # ── Plot: RMSE and run-to-run std vs t0 (the fidelity/diversity dial)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    t0_arr = args.t0_values
    mean_rmses_arr = [np.mean(per_t0[t0]["rmse_mean"]) for t0 in t0_arr]
    std_rmses_arr  = [np.mean(per_t0[t0]["rmse_std"])  for t0 in t0_arr]

    ax = axes[0]
    ax.axhline(np.mean(guess_rmses), color="gray", linestyle="--", label="Deterministic guess (t0=0)")
    ax.plot(t0_arr, mean_rmses_arr, "o-", color="#C44E52", label="Warm-started diffusion")
    ax.set_xlabel("t0 (diffusion depth)"); ax.set_ylabel("Mean RMSE")
    ax.set_title("Fidelity vs t0"); ax.legend(fontsize=8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)

    ax = axes[1]
    ax.plot(t0_arr, std_rmses_arr, "o-", color="#4C72B0")
    ax.set_xlabel("t0 (diffusion depth)"); ax.set_ylabel("Avg run-to-run RMSE std")
    ax.set_title("Diversity vs t0")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    chart_path = os.path.join(args.out_dir, "fidelity_diversity_tradeoff.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved: {chart_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
