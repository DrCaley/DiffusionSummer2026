"""
run_new_models_infer.py
=========================
Runs each of the three newly-trained models (Palette, Flow Matching,
Consistency Distillation) with the inference procedure predicted to suit it
best (see the "can they use MCG / would MCG be the best method for them"
discussion this follows up on), rather than forcing all three through the
same MCG loop that was built for an unconditional many-small-step model:

  1. Palette    — plain conditional ancestral sampling. The model already
                  saw the observation during training (concatenated as
                  input channels), so there's no "blind" unconditional model
                  to guide — just a cheap DDNM-style hard merge of the known
                  cells on top, for exactness. No gradient guidance.
  2. FlowMatch  — Euler ODE integration (continuous t in [0,1], velocity
                  parametrization) + MCG-style DPS gradient correction and a
                  hard re-noised merge at every step. Structurally the
                  closest of the three to the original many-small-step
                  regime MCG was built for, so MCG-style guidance is
                  expected to transfer well here.
  3. Consistency — multistep consistency sampling over the model's 18
                  trained anchor timesteps (Song et al. 2023, Algorithm 2),
                  with a DDNM-style hard projection of the known cells onto
                  each anchor's x0 estimate. No gradient: with only ~18 big
                  jumps instead of ~100 small ones, a single DPS-style
                  gradient step per jump is a much cruder correction than in
                  MCG's native regime, so the simpler hard-projection-only
                  approach is expected to be more robust here.

Uses the same 200-seed set as run_dpmpp_mcg.py for direct comparability
against the plain-MCG (0.0590) and DPM-Solver+++MCG (0.0666) benchmarks.

Usage:
    python3 run_new_models_infer.py --pickle data.pickle \\
        --palette_checkpoint checkpoints_palette/best_model_palette.pt \\
        --flow_checkpoint checkpoints_flow_matching/best_flow_matching_model.pt \\
        --consistency_checkpoint checkpoints_consistency/best_consistency_model.pt \\
        --n_seeds 200
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint
from repaint_infer import biased_walk_path
from flow_matching import FlowMatching

SEEDS = list(range(0, 1400, 7))   # 200 seeds — same list run_dpmpp_mcg.py uses

METHODS = ["Palette", "FlowMatch+MCG", "Consistency+DDNM"]


def _masks(x0_known, path_mask, land_mask, device):
    H, W = x0_known.shape[1:]
    x0_known_t = x0_known.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    land_t  = torch.from_numpy(land_mask).float().to(device)[None, None]
    ocean_t = 1.0 - land_t
    return H, W, x0_known_t, known_t, ocean_t


# ── 1. Palette — plain conditional ancestral sampling + hard merge ────────────

@torch.no_grad()
def palette_infer(model, diffusion, x0_known, path_mask, land_mask,
                  device="cpu", stride=10):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)
    cond = torch.cat([x0_known_t, known_t], dim=1)   # fixed for the whole trajectory

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t
    timesteps = list(range(0, diffusion.T, stride))

    for i in reversed(range(len(timesteps))):
        t_int      = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        xt = diffusion.p_sample_step(model, xt, t_int, t_prev_int, cond=cond)

        t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
        xt_known_noisy, _ = diffusion.q_sample(x0_known_t, t_prev_t)
        xt = known_t * xt_known_noisy + (1.0 - known_t) * xt
        xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ── 2. Flow Matching + MCG-style guidance ──────────────────────────────────────

def flowmatch_mcg_infer(model, fm, x0_known, path_mask, land_mask,
                        device="cpu", n_steps=100, step_size=0.04):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)

    ts = torch.linspace(1.0, 0.0, n_steps + 1).tolist()
    xt = torch.randn(1, 2, H, W, device=device) * fm.noise_std * ocean_t

    for i in range(n_steps):
        t_cur, t_next = ts[i], ts[i + 1]

        xt_in = xt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_cur, device=device)
        v_pred = model(xt_in, t_vec * fm.t_scale)

        x0_hat = xt_in - t_cur * v_pred
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        residual = known_t * (x0_hat - x0_known_t)
        norm_sq  = (residual ** 2).sum()
        grad     = torch.autograd.grad(norm_sq, xt_in)[0]

        with torch.no_grad():
            xt_next = xt_in.detach() + (t_next - t_cur) * v_pred.detach()
            norm = norm_sq.sqrt().item() + 1e-8
            xt_next = xt_next - (step_size / norm) * grad.detach()

            if t_next > 1e-6:
                noise = torch.randn_like(xt) * fm.noise_std
                x_known_next = (1.0 - t_next) * x0_known_t + t_next * noise
            else:
                x_known_next = x0_known_t

            xt = known_t * x_known_next + (1.0 - known_t) * xt_next
            xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ── 3. Consistency — multistep sampling over trained anchors + DDNM merge ─────

@torch.no_grad()
def consistency_ddnm_infer(model, diffusion, anchors, x0_known, path_mask, land_mask,
                           device="cpu"):
    H, W, x0_known_t, known_t, ocean_t = _masks(x0_known, path_mask, land_mask, device)
    anchors_desc = sorted(anchors, reverse=True)

    xt = torch.randn(1, 2, H, W, device=device) * diffusion.noise_std * ocean_t

    for idx, t_anchor in enumerate(anchors_desc):
        t_vec = torch.full((1,), t_anchor, device=device, dtype=torch.long)
        eps_like = model(xt, t_vec)
        ab = diffusion.alpha_bar[t_anchor]
        x0_hat = (xt - (1.0 - ab).sqrt() * eps_like) / ab.sqrt()
        x0_hat = x0_hat.clamp(-1.5, 1.5)

        x0_hat = known_t * x0_known_t + (1.0 - known_t) * x0_hat   # DDNM-style projection
        x0_hat = x0_hat * ocean_t

        if idx == len(anchors_desc) - 1:
            xt = x0_hat
            break

        t_next = anchors_desc[idx + 1]
        t_next_t = torch.full((1,), t_next, device=device, dtype=torch.long)
        xt, _ = diffusion.q_sample(x0_hat, t_next_t)
        xt = xt * ocean_t

    return xt.squeeze(0).cpu().numpy()


# ── Bar chart ─────────────────────────────────────────────────────────────────

def save_bar_chart(all_rmse, all_times, n_seeds, out_path):
    methods = list(all_rmse.keys())
    rmse    = [np.mean(all_rmse[m]) for m in methods]
    std     = [np.std(all_rmse[m])  for m in methods]
    times   = [np.mean(all_times[m]) for m in methods]

    colors = ["#4C72B0", "#C44E52", "#55A868"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    fig.suptitle(f"Palette / FlowMatch+MCG / Consistency+DDNM  —  {n_seeds} samples", fontsize=11)

    ax = axes[0]
    bars = ax.bar(methods, rmse, 0.5, yerr=std, capsize=5, color=colors, alpha=0.85)
    ax.set_title("Mean RMSE (± 1 std)", fontsize=10)
    ax.set_ylabel("RMSE")
    ax.set_ylim(0, max(rmse) * 1.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
    for bar, val in zip(bars, rmse):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    ax = axes[1]
    bars = ax.bar(methods, times, 0.5, color=colors, alpha=0.85)
    ax.set_title("Mean Inference Time per Sample (s)", fontsize=10)
    ax.set_ylabel("Seconds")
    ax.set_ylim(0, max(times) * 1.35)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{val:.2f}s", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",                  required=True)
    p.add_argument("--palette_checkpoint",      required=True)
    p.add_argument("--flow_checkpoint",         required=True)
    p.add_argument("--consistency_checkpoint",  required=True)
    p.add_argument("--T",           type=int, default=1000)
    p.add_argument("--stride",      type=int, default=10)
    p.add_argument("--path_steps",  type=int, default=150)
    p.add_argument("--n_seeds",     type=int, default=200)
    p.add_argument("--fm_step_size", type=float, default=0.04)
    p.add_argument("--out_dir",     default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.out_dir is None:
        args.out_dir = os.path.join(script_dir, "results",
                                    f"new_models_infer_{args.n_seeds}samples")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Device     : {device}")
    print(f"Output dir : {args.out_dir}", flush=True)

    test_ds      = OceanCurrentDataset(args.pickle, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    ocean_mask   = ~land_mask_np
    n_test       = len(test_ds)

    # ---- Load Palette ----
    pal_ckpt = torch.load(args.palette_checkpoint, map_location=device, weights_only=False)
    pal_args = pal_ckpt.get("args", {})
    palette_model = Repaint(in_ch=pal_args.get("in_ch", 5), out_ch=pal_args.get("out_ch", 2),
                            base_ch=pal_args.get("base_ch", 64), time_dim=pal_args.get("time_dim", 256)).to(device)
    palette_model.load_state_dict(pal_ckpt["model"])
    palette_model.eval()
    pal_diffusion = DDPM(T=args.T, beta_schedule=pal_ckpt.get("schedule", "linear"),
                         device=device, noise_std=pal_ckpt.get("noise_std", 1.0))
    print(f"Loaded Palette      : epoch={pal_ckpt.get('epoch','?')}  val_loss={pal_ckpt.get('val_loss','?')}")

    # ---- Load Flow Matching ----
    fm_ckpt = torch.load(args.flow_checkpoint, map_location=device, weights_only=False)
    fm_args = fm_ckpt.get("args", {})
    fm_model = Repaint(in_ch=fm_args.get("in_ch", 2), out_ch=fm_args.get("out_ch", 2),
                       base_ch=fm_args.get("base_ch", 64), time_dim=fm_args.get("time_dim", 256)).to(device)
    fm_model.load_state_dict(fm_ckpt["model"])
    fm_model.eval()
    fm = FlowMatching(noise_std=fm_ckpt.get("noise_std", 1.0), device=device,
                      t_scale=fm_ckpt.get("t_scale", 1000.0))
    print(f"Loaded FlowMatch    : epoch={fm_ckpt.get('epoch','?')}  val_loss={fm_ckpt.get('val_loss','?')}")

    # ---- Load Consistency (EMA target network) ----
    con_ckpt = torch.load(args.consistency_checkpoint, map_location=device, weights_only=False)
    con_args = con_ckpt.get("args", {})
    con_model = Repaint(in_ch=2, out_ch=2, base_ch=con_args.get("base_ch", 64),
                        time_dim=con_args.get("time_dim", 256)).to(device)
    con_model.load_state_dict(con_ckpt["ema_model"])
    con_model.eval()
    anchors = con_ckpt["anchors"]
    con_diffusion = DDPM(T=con_args.get("T", 1000), beta_schedule=con_ckpt.get("schedule", "linear"),
                         device=device, noise_std=con_ckpt.get("noise_std", 1.0))
    print(f"Loaded Consistency  : epoch={con_ckpt.get('epoch','?')}  val_loss={con_ckpt.get('val_loss','?')}  "
          f"anchors={anchors}\n", flush=True)

    seeds   = SEEDS[:args.n_seeds]
    n_total = len(seeds)

    all_rmse  = {m: [] for m in METHODS}
    all_times = {m: [] for m in METHODS}
    rows = []

    for run_i, seed in enumerate(seeds):
        sample_idx = seed % n_test
        x0_true    = test_ds[sample_idx]
        true_np    = x0_true.numpy()
        path_mask  = biased_walk_path(land_mask_np, n_steps=args.path_steps, seed=seed)

        x0_obs = x0_true.clone()
        x0_obs[:, ~torch.from_numpy(path_mask)] = 0.0

        print(f"[{run_i+1:03d}/{n_total:03d}]  seed={seed}  test_idx={sample_idx}", flush=True)
        row = [seed, sample_idx]

        def run_method(name, fn, *fn_args, **fn_kwargs):
            t0   = time.perf_counter()
            pred = fn(*fn_args, **fn_kwargs)
            t    = time.perf_counter() - t0
            rmse = float(np.sqrt(np.mean(
                (pred[:, ocean_mask] - true_np[:, ocean_mask])**2)))
            all_rmse[name].append(rmse)
            all_times[name].append(t)
            print(f"  {name:<18}: RMSE={rmse:.4f}  t={t:.2f}s", flush=True)
            return rmse, t

        r, t = run_method("Palette", palette_infer, palette_model, pal_diffusion,
                          x0_obs, path_mask, land_mask_np, device=device, stride=args.stride)
        row += [r, t]
        r, t = run_method("FlowMatch+MCG", flowmatch_mcg_infer, fm_model, fm,
                          x0_obs, path_mask, land_mask_np, device=device,
                          n_steps=args.T // args.stride, step_size=args.fm_step_size)
        row += [r, t]
        r, t = run_method("Consistency+DDNM", consistency_ddnm_infer, con_model, con_diffusion, anchors,
                          x0_obs, path_mask, land_mask_np, device=device)
        row += [r, t]

        rows.append(row)

    # ── CSV
    csv_path = os.path.join(args.out_dir, "results.csv")
    header = ["seed", "test_idx"]
    for m in METHODS:
        key = m.replace(" ", "_").replace("+", "_")
        header += [f"{key}_rmse", f"{key}_time"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # ── Summary
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Palette / FlowMatch+MCG / Consistency+DDNM  —  {n_total} samples\n\n")
        f.write(f"{'Method':<20} {'Mean RMSE':>10} {'Std RMSE':>10} "
                f"{'Min':>8} {'Max':>8} {'Mean Time(s)':>13}\n")
        f.write("-" * 75 + "\n")
        for m in METHODS:
            rs = all_rmse[m]; ts = all_times[m]
            f.write(f"{m:<20} {np.mean(rs):>10.4f} {np.std(rs):>10.4f} "
                    f"{np.min(rs):>8.4f} {np.max(rs):>8.4f} {np.mean(ts):>13.2f}\n")

    print(f"\nCSV saved     : {csv_path}")
    print(f"Summary saved : {summary_path}")

    chart_path = os.path.join(args.out_dir, "bar_chart.png")
    save_bar_chart(all_rmse, all_times, n_total, chart_path)


if __name__ == "__main__":
    main()
