"""
run_linear_vs_stream_mcg_100seeds.py
=====================================
Head-to-head comparison of two INDEPENDENTLY TRAINED ocean-current diffusion
models, both run with MCG (manifold constrained gradient, Chung et al. 2022
DPS-gradient + hard re-noised merge, z=0.04) guided inference from a biased
random-walk observation path, over the same 100 seeds.

  Model A -- "linear" Repaint UNet (unconditional, linear-beta schedule,
             curl/div-regularized), checkpoint best_model_linear.pt.
             Data: data.pickle (random train/val/test split), evaluated on
             the test split.

  Model B -- StreamDDPM (conditional stream-function DDPM + heteroscedastic
             magnitude UNet), from the ddpm_library package's bundled
             weights (stream_dir_weights.pt + stream_mag_weights.pt).
             Data: data_chrono_raw.pickle (chronological split of the SAME
             St. John Rams Head ROMS grid -- land masks are byte-identical
             to data.pickle's), evaluated on the test split, conditioned on
             real temporal priors (lags 13h/25h) drawn from the same file.

Both models get T=1000 total steps, subsampled to 100 reverse steps
(stride=10 for A; inference_steps=100 for B, same T // n_steps=10 spacing).

SEEDS = range(0, 700, 7) -- same 100-seed convention already used elsewhere
in this project (run_mcg_dps_100seeds_3runs.py etc). For each seed: model A
picks test_idx = seed % n_test_A and its own biased_walk_path(seed=seed);
model B picks test_idx = seed % n_test_B and ITS OWN biased_walk_path
(from ddpm_library.stream.paths), also seed=seed. The two vendored
biased_walk_path implementations differ by a small reverse-step weight
constant (0.05 vs 0.001), so paths are algorithmically the same recipe with
the same seed, not bit-identical arrays -- worth knowing when reading
per-seed path-coverage numbers.

Usage:
    python run_linear_vs_stream_mcg_100seeds.py \
        --pickle_a /workspace/DiffusionSummer2026/data.pickle \
        --checkpoint_a /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \
        --pickle_b /root/stride_cond/data_chrono_raw.pickle \
        --ddpm_root /root/ddpm_library_min \
        --out_dir results/linear_vs_stream_mcg_z0.04_100seeds \
        --n_seeds 100
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)  # dataset.py / diffusion.py / repaint_model.py / repaint_infer.py

SEEDS = list(range(0, 700, 7))  # 100 seeds: 0, 7, 14, ..., 693


# ---------------------------------------------------------------------------
# Model A: linear Repaint UNet -- MCG z=0.04
# (mirrors run_mcg_dps_100seeds_3runs.py::mcg_infer, with an explicit
#  per-seed torch seed so the whole sweep is reproducible)
# ---------------------------------------------------------------------------

def mcg_infer_a(model, diffusion, x0_known, path_mask, land_mask,
                device="cpu", stride=10, step_size=0.04, seed=0):
    H, W = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t = torch.from_numpy(land_mask).float().to(device)[None, None]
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

    return xt.squeeze(0).cpu().numpy()


# ---------------------------------------------------------------------------
# Model B: StreamDDPM (conditional stream-function + hetero magnitude) -- MCG z=0.04
# Adapted from mcg_infer_a: same DPS-gradient + hard-renoise-merge recipe,
# but the model is x0-parameterized and additionally conditioned on `cond`
# (obs + temporal priors + geometry), so the gradient correction stacks on
# top of the model's own conditioning rather than replacing it.
# ---------------------------------------------------------------------------

def stream_mcg_infer(stream_model, diffusion, cond, x0_known_t, path_mask, land_np,
                      pred_type, device, inference_steps=100, step_size=0.04, seed=0):
    from ddpm_library.stream import eps_wrapper_for, x0_from_output

    H, W = land_np.shape
    ocean_t = torch.from_numpy(~land_np).float().to(device)[None, None]
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    cond_b = cond.unsqueeze(0).to(device)
    ns = diffusion.noise_scale

    torch.manual_seed(seed)
    xt = diffusion._sample_noise(torch.empty(1, 2, H, W, device=device))
    xt = xt * ns * ocean_t

    schedule = diffusion.build_inference_schedule(inference_steps)
    for t_int, t_prev_int in schedule:
        xt_in = xt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        model_out = stream_model(xt_in, t_vec, cond_b)
        x0_hat = x0_from_output(diffusion, xt_in, model_out, t_vec, pred_type)
        x0_hat = x0_hat.clamp(-3.0 * ns, 3.0 * ns)

        residual = known_t * (x0_hat - x0_known_t)
        norm_sq = (residual ** 2).sum()
        grad = torch.autograd.grad(norm_sq, xt_in)[0]

        eps_model = eps_wrapper_for(stream_model, diffusion, pred_type, cond=cond_b)
        with torch.no_grad():
            xt_unknown = diffusion.p_sample_step(eps_model, xt_in.detach(), t_int, t_prev_int)
            norm = norm_sq.sqrt().item() + 1e-8
            xt_unknown = xt_unknown - (step_size / norm) * grad.detach()

            if t_prev_int >= 0:
                ab_prev = diffusion.alpha_bar[t_prev_int]
                noise = diffusion._sample_noise(x0_known_t)
                xt_known_noisy = ab_prev.sqrt() * x0_known_t + (1.0 - ab_prev).sqrt() * ns * noise
                xt = known_t * xt_known_noisy + (1.0 - known_t) * xt_unknown
            else:
                xt = known_t * x0_known_t + (1.0 - known_t) * xt_unknown
            xt = xt * ocean_t

    return xt.squeeze(0).detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def build_model_a(pickle_a, checkpoint_a, device):
    from dataset import OceanCurrentDataset
    from diffusion import DDPM
    from repaint_model import Repaint
    from repaint_infer import biased_walk_path

    test_ds = OceanCurrentDataset(pickle_a, split=2)
    land_mask_np = test_ds.land_mask.numpy()

    ckpt = torch.load(checkpoint_a, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch = ckpt_args.get("base_ch", 64)
    time_dim = ckpt_args.get("time_dim", 256)
    T = ckpt_args.get("T", 1000)
    schedule = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std")
    if noise_std is None:
        train_ds = OceanCurrentDataset(pickle_a, split=0)
        noise_std = float(train_ds.data[:, :, ~train_ds.land_mask].std())

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    diffusion = DDPM(T=T, beta_schedule=schedule, device=device, noise_std=noise_std)
    print(f"[Model A] linear Repaint  epoch={ckpt.get('epoch', '?')}  "
          f"val_loss={ckpt.get('val_loss', float('nan')):.5f}  schedule={schedule}  "
          f"noise_std={noise_std:.5f}  T={T}  n_test={len(test_ds)}")

    return dict(model=model, diffusion=diffusion, test_ds=test_ds,
                land_mask=land_mask_np, T=T, biased_walk_path=biased_walk_path)


def build_model_b(pickle_b, ddpm_root, device, path_steps):
    sys.path.insert(0, os.path.join(ddpm_root, "src"))
    sys.path.insert(0, os.path.join(ddpm_root, "scripts"))
    from stream_eval_lib import StreamEvalContext

    ctx = StreamEvalContext(pickle_path=pickle_b, device=device, path_steps=path_steps)
    print(f"[Model B] StreamDDPM  pred_type={ctx.pred_type}  cond_ch={ctx.cond_ch}  "
          f"T={ctx.diffusion.T}  lags={ctx.lags}  n_test={len(ctx.valid)}  "
          f"data_std={ctx.data_std:.5f}")
    return ctx


def compute_rmse(pred_phys, true_phys, ocean_mask):
    return float(np.sqrt(np.mean(
        (pred_phys[:, ocean_mask] - true_phys[:, ocean_mask]) ** 2
    )))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _quiver(ax, u, v, land_mask, title, step=2):
    H, W = u.shape
    ax.imshow(land_mask, origin="lower",
              cmap=plt.matplotlib.colors.ListedColormap(["white", "black"]),
              extent=[-0.5, W - 0.5, -0.5, H - 0.5], aspect="auto", zorder=0)
    yq, xq = np.mgrid[0:H:step, 0:W:step]
    uq, vq = u[::step, ::step], v[::step, ::step]
    mq = np.sqrt(uq ** 2 + vq ** 2)
    mask = ~np.isnan(uq) & ~land_mask[::step, ::step]
    if mask.any():
        ax.quiver(xq[mask], yq[mask], uq[mask], vq[mask], mq[mask],
                  cmap="cool", scale=12, width=0.003, zorder=2)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


def _path_panel(ax, land_mask, path_mask, title):
    H, W = land_mask.shape
    ax.imshow(land_mask, origin="lower",
              cmap=plt.matplotlib.colors.ListedColormap(["white", "black"]),
              extent=[-0.5, W - 0.5, -0.5, H - 0.5], aspect="auto", zorder=0)
    disp = np.zeros_like(land_mask, dtype=float)
    disp[path_mask] = 1.0
    ax.imshow(disp, origin="lower", cmap="Reds", alpha=0.85,
              extent=[-0.5, W - 0.5, -0.5, H - 0.5], aspect="auto", zorder=1, vmin=0, vmax=1)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


def save_comparison_image(true_a, path_a, pred_a, land_a,
                          true_b, path_b, pred_b, land_b,
                          seed, rmse_a, rmse_b, out_path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    err_a = np.sqrt(((pred_a - true_a) ** 2).sum(axis=0))
    err_a[land_a] = np.nan
    err_b = np.sqrt(((pred_b - true_b) ** 2).sum(axis=0))
    err_b[land_b] = np.nan

    _quiver(axes[0, 0], true_a[0].T, true_a[1].T, land_a.T, "A: linear -- Ground truth")
    _path_panel(axes[0, 1], land_a.T, path_a.T, f"A: path (seed={seed})")
    _quiver(axes[0, 2], pred_a[0].T, pred_a[1].T, land_a.T, f"A: MCG z=0.04 pred (RMSE={rmse_a:.4f})")
    im = axes[0, 3].imshow(np.ma.masked_invalid(err_a.T), origin="lower", cmap="hot_r", aspect="auto")
    axes[0, 3].set_title("A: |error|", fontsize=10); axes[0, 3].set_xticks([]); axes[0, 3].set_yticks([])
    plt.colorbar(im, ax=axes[0, 3], shrink=0.7)

    _quiver(axes[1, 0], true_b[0].T, true_b[1].T, land_b.T, "B: stream -- Ground truth")
    _path_panel(axes[1, 1], land_b.T, path_b.T, f"B: path (seed={seed})")
    _quiver(axes[1, 2], pred_b[0].T, pred_b[1].T, land_b.T, f"B: MCG z=0.04 pred (RMSE={rmse_b:.4f})")
    im = axes[1, 3].imshow(np.ma.masked_invalid(err_b.T), origin="lower", cmap="hot_r", aspect="auto")
    axes[1, 3].set_title("B: |error|", fontsize=10); axes[1, 3].set_xticks([]); axes[1, 3].set_yticks([])
    plt.colorbar(im, ax=axes[1, 3], shrink=0.7)

    plt.suptitle(f"Model A (linear Repaint) vs Model B (StreamDDPM) -- seed {seed}, MCG z=0.04",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved comparison image: {out_path}")


def save_bar_chart(rmses_a, rmses_b, times_a, times_b, n_seeds, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 6))
    labels = ["A: linear\n(Repaint)", "B: stream\n(StreamDDPM)"]
    colors = ["#4C72B0", "#C44E52"]

    ax = axes[0]
    means = [np.mean(rmses_a), np.mean(rmses_b)]
    stds = [np.std(rmses_a), np.std(rmses_b)]
    x = np.arange(2)
    bars = ax.bar(x, means, 0.5, yerr=stds, capsize=5, color=colors, alpha=0.85)
    ax.set_title(f"Mean RMSE (+/-1 std), n={n_seeds} seeds", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.4f}",
                ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    tmeans = [np.mean(times_a), np.mean(times_b)]
    bars = ax.bar(x, tmeans, 0.5, color=colors, alpha=0.85)
    ax.set_title("Mean inference time / sample (s)", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
    for b, v in zip(bars, tmeans):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}s",
                ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle_a", default="/workspace/DiffusionSummer2026/data.pickle")
    p.add_argument("--checkpoint_a", default="/root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt")
    p.add_argument("--pickle_b", default="/root/stride_cond/data_chrono_raw.pickle")
    p.add_argument("--ddpm_root", default="/root/ddpm_library_min")
    p.add_argument("--z", type=float, default=0.04, help="MCG step size (zeta)")
    p.add_argument("--stride", type=int, default=10, help="Model A: T // stride reverse steps")
    p.add_argument("--inference_steps_b", type=int, default=100, help="Model B: reverse steps")
    p.add_argument("--path_steps", type=int, default=150)
    p.add_argument("--n_seeds", type=int, default=100, help="How many of the 100 seeds to run")
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.out_dir is None:
        args.out_dir = os.path.join(SCRIPT_DIR, "results", "linear_vs_stream_mcg_z0.04_100seeds")
    os.makedirs(args.out_dir, exist_ok=True)

    seeds = SEEDS[:args.n_seeds]

    print(f"Device       : {device}")
    print(f"Seeds        : {len(seeds)} ({seeds[0]}..{seeds[-1]})")
    print(f"z (MCG step) : {args.z}")
    print(f"Out dir      : {args.out_dir}", flush=True)

    A = build_model_a(args.pickle_a, args.checkpoint_a, device)
    ctx = build_model_b(args.pickle_b, args.ddpm_root, device, path_steps=args.path_steps)

    ocean_mask_a = ~A["land_mask"]
    ocean_mask_b = ~ctx.land_np
    n_test_a = len(A["test_ds"])
    n_test_b = len(ctx.valid)

    rows = []
    t_start_all = time.time()

    for k, seed in enumerate(seeds):
        # ---- Model A ----
        idx_a = seed % n_test_a
        x0_true_a = A["test_ds"][idx_a]
        true_np_a = x0_true_a.numpy()
        path_mask_a = A["biased_walk_path"](A["land_mask"], n_steps=args.path_steps, seed=seed)
        x0_obs_a = x0_true_a.clone()
        x0_obs_a[:, ~torch.from_numpy(path_mask_a)] = 0.0

        t0 = time.time()
        pred_a = mcg_infer_a(A["model"], A["diffusion"], x0_obs_a, path_mask_a, A["land_mask"],
                             device=device, stride=args.stride, step_size=args.z, seed=seed)
        t_a = time.time() - t0
        rmse_a = compute_rmse(pred_a, true_np_a, ocean_mask_a)

        # ---- Model B ----
        src_idx = seed % n_test_b
        cond, target, path_mask_b, cov, frame_id = ctx.frame_conditioning(src_idx, seed=seed)
        x0_known_b = torch.from_numpy(target).float().to(device)[None]

        t0 = time.time()
        pred_b_std = stream_mcg_infer(
            ctx.model, ctx.diffusion, cond, x0_known_b, path_mask_b, ctx.land_np,
            ctx.pred_type, device, inference_steps=args.inference_steps_b,
            step_size=args.z, seed=seed,
        )
        t_b = time.time() - t0
        pred_b_phys = pred_b_std * ctx.data_std + ctx.data_mean
        true_b_phys = target * ctx.data_std + ctx.data_mean
        rmse_b = compute_rmse(pred_b_phys, true_b_phys, ocean_mask_b)

        rows.append(dict(seed=seed,
                         rmse_linear=rmse_a, time_linear_s=t_a,
                         rmse_stream=rmse_b, time_stream_s=t_b,
                         frame_id_stream=frame_id, path_coverage_pct_stream=cov))

        print(f"[{k + 1:3d}/{len(seeds)}] seed={seed:3d}  "
              f"A(linear) RMSE={rmse_a:.4f} ({t_a:5.1f}s)   "
              f"B(stream) RMSE={rmse_b:.4f} ({t_b:5.1f}s)", flush=True)

        if k == 0:
            save_comparison_image(
                true_np_a, path_mask_a, pred_a, A["land_mask"],
                true_b_phys, path_mask_b, pred_b_phys, ctx.land_np,
                seed, rmse_a, rmse_b,
                os.path.join(args.out_dir, f"seed{seed}_comparison.png"),
            )

    total_time = time.time() - t_start_all

    # ---- CSV ----
    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {csv_path}")

    # ---- Bar chart ----
    rmses_a = [r["rmse_linear"] for r in rows]
    rmses_b = [r["rmse_stream"] for r in rows]
    times_a = [r["time_linear_s"] for r in rows]
    times_b = [r["time_stream_s"] for r in rows]
    save_bar_chart(rmses_a, rmses_b, times_a, times_b, len(seeds),
                   os.path.join(args.out_dir, "bar_chart.png"))

    # ---- Summary ----
    lines = []
    lines.append("linear Repaint (Model A) vs StreamDDPM (Model B) -- MCG z=%.3f, %d seeds"
                 % (args.z, len(seeds)))
    lines.append("=" * 78)
    lines.append(f"Model A checkpoint : {args.checkpoint_a}")
    lines.append(f"Model A data       : {args.pickle_a}  (test split, n={n_test_a})")
    lines.append(f"Model A steps      : T={A['T']}, stride={args.stride} "
                 f"({len(range(0, A['T'], args.stride))} reverse steps)")
    lines.append("")
    lines.append(f"Model B weights    : ddpm_library bundled stream_dir/mag weights")
    lines.append(f"Model B data       : {args.pickle_b}  (chrono test split, n={n_test_b})")
    lines.append(f"Model B steps      : T={ctx.diffusion.T}, inference_steps={args.inference_steps_b}")
    lines.append("")
    lines.append(f"path_steps (both)  : {args.path_steps}  (biased_walk_path, straight_bias=0.75)")
    lines.append(f"Total wall time    : {total_time / 60:.1f} min")
    lines.append("")
    lines.append(f"{'Model':<12} {'Mean RMSE':>10} {'Std':>8} {'Min':>8} {'Max':>8} {'Mean time(s)':>14}")
    lines.append("-" * 70)
    lines.append(f"{'A (linear)':<12} {np.mean(rmses_a):>10.4f} {np.std(rmses_a):>8.4f} "
                 f"{np.min(rmses_a):>8.4f} {np.max(rmses_a):>8.4f} {np.mean(times_a):>14.1f}")
    lines.append(f"{'B (stream)':<12} {np.mean(rmses_b):>10.4f} {np.std(rmses_b):>8.4f} "
                 f"{np.min(rmses_b):>8.4f} {np.max(rmses_b):>8.4f} {np.mean(times_b):>14.1f}")
    lines.append("")
    lines.append("Per-seed breakdown:")
    for r in rows:
        lines.append(f"  seed {r['seed']:3d}: A={r['rmse_linear']:.4f}  "
                     f"B={r['rmse_stream']:.4f}  (B path coverage={r['path_coverage_pct_stream']:.1f}%)")

    report = "\n".join(lines)
    print("\n" + report)
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(report + "\n")
    print(f"\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
