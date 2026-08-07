"""
visualize_warmstart_t0.py
============================
Visual comparison for a fixed t0: Ground Truth | Deterministic guess (t0=0)
| N stochastic warm-started-diffusion samples (same t0, fresh noise each),
for a handful of seeds. Row 2 shows the |error| map for each panel.

Usage:
    python3 visualize_warmstart_t0.py \\
        --pickle /root/ocean_ddpm/data_local.pickle \\
        --hetero_checkpoint /root/NeuralOperator/checkpoints_fno_hetero/best_fno_hetero.pt \\
        --ddpm_checkpoint /root/NeuralOperator/checkpoints_fno_ddpm/best_fno_ddpm_linear.pt \\
        --out_dir /root/NeuralOperator/results/warmstart_t0_200_visual \\
        --seeds 0 7 14 --t0 200 --n_samples 3 --stride 5
"""

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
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


def _ext(H, W):
    return [-0.5, W - 0.5, -0.5, H - 0.5]


def plot_quiver(ax, field, land_mask, vmax_spd, title, step=2):
    H, W  = land_mask.shape
    u, v  = field[0].T, field[1].T
    lm    = land_mask.T
    speed = np.ma.masked_where(lm, np.sqrt(u**2 + v**2))

    im = ax.imshow(speed, origin="lower", cmap="cool", vmin=0, vmax=vmax_spd,
                   extent=_ext(W, H), aspect="auto", zorder=0)
    ax.imshow(lm, origin="lower",
              cmap=mcolors.ListedColormap(["none", "black"]),
              extent=_ext(W, H), aspect="auto", zorder=1)

    yq, xq = np.mgrid[0:W:step, 0:H:step]
    mask = ~lm[::step, ::step]
    ax.quiver(xq[mask], yq[mask], u[::step, ::step][mask], v[::step, ::step][mask],
              color="black", scale=12, width=0.003, zorder=2)

    ax.set_xlim(-0.5, H - 0.5); ax.set_ylim(-0.5, W - 0.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    return im


def plot_error(ax, pred, truth, land_mask, vmax_err, title):
    H, W = land_mask.shape
    err  = np.sqrt((pred[0]-truth[0])**2 + (pred[1]-truth[1])**2)
    ed   = err.T.astype(float)
    ed[land_mask.T] = np.nan

    ax.imshow(np.zeros((W, H, 3)), origin="lower", extent=_ext(W, H), aspect="auto")
    im = ax.imshow(ed, origin="lower", cmap="hot_r",
                   norm=mcolors.Normalize(0, vmax_err),
                   extent=_ext(W, H), aspect="auto")

    ax.set_xlim(-0.5, H - 0.5); ax.set_ylim(-0.5, W - 0.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    return im


def compute_rmse(pred, truth, ocean_mask):
    pu, pv = pred[0][ocean_mask],  pred[1][ocean_mask]
    tu, tv = truth[0][ocean_mask], truth[1][ocean_mask]
    return float(np.sqrt(np.mean((pu - tu)**2 + (pv - tv)**2)))


@torch.no_grad()
def warmstart_repaint(model, diffusion, x0_guess, x0_known_true, path_mask_t, ocean_mask_t,
                      t0, stride, device):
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",            default="/root/ocean_ddpm/data_local.pickle")
    p.add_argument("--hetero_checkpoint", required=True)
    p.add_argument("--ddpm_checkpoint",   required=True)
    p.add_argument("--diffusion_dir",     default=None)
    p.add_argument("--out_dir",           default="warmstart_t0_visual")
    p.add_argument("--seeds",             type=int, nargs="+", default=[0, 7, 14])
    p.add_argument("--t0",                type=int, default=200)
    p.add_argument("--n_samples",         type=int, default=3)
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

    het_ckpt = torch.load(args.hetero_checkpoint, map_location="cpu", weights_only=False)
    het_args = het_ckpt.get("args", {})
    hetero = FNOHetero(
        in_ch=4, out_ch=2, width=het_args.get("width", 64),
        modes1=het_args.get("modes1", 16), modes2=het_args.get("modes2", 16),
        n_layers=het_args.get("n_layers", 4),
    ).to(device)
    hetero.load_state_dict(het_ckpt["model"])
    hetero.eval()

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
    diffusion = DDPM(T=T, beta_schedule=schedule, device=device, noise_std=noise_std)
    print(f"Loaded models. t0={args.t0}, stride={args.stride}")

    test_ds    = OceanCurrentDataset(args.pickle, split=2)
    land_mask  = test_ds.land_mask.numpy()
    ocean_mask = ~land_mask
    ocean_t    = torch.from_numpy(ocean_mask).float()[None, None].to(device)
    n_test     = len(test_ds)

    n_cols = 2 + args.n_samples  # Ground Truth, Guess, then N samples

    with torch.no_grad():
        for seed in args.seeds:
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
            rmse_guess = compute_rmse(guess_np, true_np, ocean_mask)

            samples_np = []
            rmses = []
            for k in range(args.n_samples):
                xt_final = warmstart_repaint(
                    model, diffusion, x0_guess, x0_true_t, path_t, ocean_t,
                    t0=args.t0, stride=args.stride, device=device,
                )
                pred_np = xt_final.squeeze(0).cpu().numpy()
                samples_np.append(pred_np)
                rmses.append(compute_rmse(pred_np, true_np, ocean_mask))

            print(f"seed={seed}  guess_rmse={rmse_guess:.4f}  "
                  f"sample_rmses={['%.4f' % r for r in rmses]}")

            spd_true = np.sqrt(true_np[0]**2 + true_np[1]**2)
            vmax_spd = float(np.percentile(spd_true[ocean_mask], 98))
            all_errs = [np.sqrt((guess_np[0]-true_np[0])**2 + (guess_np[1]-true_np[1])**2)[ocean_mask]]
            for s in samples_np:
                all_errs.append(np.sqrt((s[0]-true_np[0])**2 + (s[1]-true_np[1])**2)[ocean_mask])
            vmax_err = float(np.percentile(np.concatenate(all_errs), 98))

            fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 6.4), constrained_layout=True)
            fig.suptitle(f"Warm-started diffusion, t0={args.t0}  —  seed={seed}  "
                        f"(guess RMSE={rmse_guess:.4f})", fontsize=12, fontweight="bold")

            im_spd = plot_quiver(axes[0, 0], true_np, land_mask, vmax_spd, "Ground Truth")
            plot_quiver(axes[0, 1], guess_np, land_mask, vmax_spd,
                       f"Guess (t0=0)\nRMSE={rmse_guess:.4f}")
            for k in range(args.n_samples):
                plot_quiver(axes[0, 2+k], samples_np[k], land_mask, vmax_spd,
                           f"Sample {k+1} (t0={args.t0})\nRMSE={rmses[k]:.4f}")
            fig.colorbar(im_spd, ax=axes[0, :], location="right", shrink=0.7, label="Speed", pad=0.01)

            axes[1, 0].axis("off")
            im_err = plot_error(axes[1, 1], guess_np, true_np, land_mask, vmax_err,
                               f"Error (guess)\nRMSE={rmse_guess:.4f}")
            for k in range(args.n_samples):
                plot_error(axes[1, 2+k], samples_np[k], true_np, land_mask, vmax_err,
                          f"Error (sample {k+1})\nRMSE={rmses[k]:.4f}")
            fig.colorbar(im_err, ax=axes[1, 1:], location="right", shrink=0.7,
                        label="|error| speed", pad=0.01)

            out_path = os.path.join(args.out_dir, f"warmstart_t0{args.t0}_seed{seed:03d}.png")
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
