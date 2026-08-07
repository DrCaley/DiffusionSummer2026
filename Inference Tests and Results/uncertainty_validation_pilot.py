"""
uncertainty_validation_pilot.py
=================================
Adapts "Conditional DDPM/testing/uncertainty_validation.py"'s procedure --
does the model's ensemble spread match the REAL (empirical) data-manifold
spread given the same observations? -- to compare Model A (linear Repaint,
unconditional) against Model B (StreamDDPM direction model) side by side.

For each of n_seeds source frames (own dataset per model):
  1. reveal a short biased-walk path (path_steps, default 90 -- deliberately
     short, per the original script's "short known path" design, so there's
     real ambiguity left for uncertainty to be meaningful)
  2. EMPIRICAL posterior: the source field + (n-1) other real dataset frames
     whose values on the known cells best match it (Model B additionally
     matches on temporal-prior distance, via StreamEvalContext.empirical_
     neighbours -- exactly the original script's --match_priors mode; Model
     A has no temporal priors, so it matches on observed cells only)
  3. MODEL posterior: n independent draws from the SAME known information --
     Model A: n MCG (z=0.04) draws, different noise seed each (MCG is the
       only way to make an unconditional model respect fixed observations)
     Model B: n plain ancestral draws (no MCG -- matches the original
       script exactly, since this conditional model already ingests the
       observations as input channels)
  4. directional / magnitude / vector spread maps for both -> Pearson r
     (three flavors), per uncertainty_validation.py's own metric set

Reports per-seed r_dir/r_mag/r_vec for A and B, plus aggregate mean/std, so
you can see whose ensemble uncertainty is better calibrated to the real data.

Usage (from /root/Repaint_vs_DPS/):
    python uncertainty_validation_pilot.py \
        --pickle_a /workspace/DiffusionSummer2026/data.pickle \
        --checkpoint_a /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \
        --pickle_b /root/stride_cond/data_chrono_raw.pickle \
        --ddpm_root /root/ddpm_library_min \
        --n_seeds 50 --n 10 --path_steps 90 \
        --out_dir results/uncertainty_validation_pilot50
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)  # dataset.py / diffusion.py / repaint_model.py / repaint_infer.py

SEEDS = list(range(0, 700, 7))  # same 100-seed convention; pilot uses a prefix


# ---------------------------------------------------------------------------
# Shared metric helpers (ported verbatim from uncertainty_validation.py /
# infer_cond.py in "Conditional DDPM/testing/")
# ---------------------------------------------------------------------------

def pcorr(a, b, eps=1e-12):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def unit_normalize(field_np, ocean_np, eps=1e-8):
    u, v = field_np[0], field_np[1]
    mag = np.sqrt(u ** 2 + v ** 2)
    safe = mag > eps
    uh = np.zeros_like(u); vh = np.zeros_like(v)
    uh[safe] = u[safe] / mag[safe]
    vh[safe] = v[safe] / mag[safe]
    uh[~ocean_np] = 0.0; vh[~ocean_np] = 0.0
    return uh, vh, mag


def directional_spread(members, ocean_np, eps=1e-8):
    """Per-cell circular spread (1 - resultant length) across the ensemble."""
    us, vs = [], []
    for m in members:
        uh, vh, _ = unit_normalize(m, ocean_np, eps)
        us.append(uh); vs.append(vh)
    mean_u = np.mean(us, axis=0); mean_v = np.mean(vs, axis=0)
    R = np.sqrt(mean_u ** 2 + mean_v ** 2)
    spread = 1.0 - R
    spread[~ocean_np] = np.nan
    return spread.astype(np.float32)


def magnitude_std_map(members, ocean_np):
    arr = np.stack(members, axis=0)
    spd = np.sqrt((arr ** 2).sum(axis=1))
    out = spd.std(axis=0).astype(np.float32)
    out[~ocean_np] = np.nan
    return out


def vector_std_map(members, ocean_np):
    arr = np.stack(members, axis=0)
    mean = arr.mean(axis=0, keepdims=True)
    dev2 = ((arr - mean) ** 2).sum(axis=1)
    out = np.sqrt(dev2.mean(axis=0)).astype(np.float32)
    out[~ocean_np] = np.nan
    return out


def three_correlations(empirical, members, ocean_np):
    emp_dir = directional_spread(empirical, ocean_np)
    mod_dir = directional_spread(members, ocean_np)
    emp_mag = magnitude_std_map(empirical, ocean_np)
    mod_mag = magnitude_std_map(members, ocean_np)
    emp_vec = vector_std_map(empirical, ocean_np)
    mod_vec = vector_std_map(members, ocean_np)
    valid = (ocean_np & np.isfinite(emp_dir) & np.isfinite(mod_dir)
             & np.isfinite(emp_mag) & np.isfinite(mod_mag))
    r_dir = pcorr(emp_dir[valid], mod_dir[valid])
    r_mag = pcorr(emp_mag[valid], mod_mag[valid])
    r_vec = pcorr(emp_vec[valid], mod_vec[valid])
    return r_dir, r_mag, r_vec


# ---------------------------------------------------------------------------
# Model A: linear Repaint (unconditional) -- MCG z=0.04 ensemble
# ---------------------------------------------------------------------------

def build_model_a(pickle_a, checkpoint_a, device):
    from dataset import OceanCurrentDataset
    from diffusion import DDPM
    from repaint_model import Repaint
    from repaint_infer import biased_walk_path

    test_ds = OceanCurrentDataset(pickle_a, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    fields_np = test_ds.data.numpy()  # (N, 2, H, W) raw physical units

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
          f"schedule={schedule}  noise_std={noise_std:.5f}  T={T}  "
          f"n_test={len(test_ds)}", flush=True)

    return dict(model=model, diffusion=diffusion, fields=fields_np,
               land_mask=land_mask_np, n_test=len(test_ds),
               biased_walk_path=biased_walk_path)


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


def empirical_neighbours_a(fields_np, src_idx, path_mask, ocean_np, n=10):
    """Nearest OTHER frames in data.pickle's test split by observed-path match
    only (Model A has no temporal priors to also match on)."""
    known = path_mask & ocean_np
    src = fields_np[src_idx]
    obs_src = src[:, known]
    obs_all = fields_np[:, :, known]
    npath = max(int(known.sum()), 1)
    dist = ((obs_all - obs_src[None]) ** 2).sum(axis=(1, 2)) / (2 * npath)
    dist[src_idx] = np.inf  # exclude self
    order = np.argsort(dist)[: n - 1]
    return [src] + [fields_np[p] for p in order]


def eval_seed_a(ctx, seed, n, path_steps, device):
    land_np = ctx["land_mask"]; ocean_np = ~land_np
    src_idx = seed % ctx["n_test"]
    path_mask = ctx["biased_walk_path"](land_np, n_steps=path_steps, seed=seed)

    src = ctx["fields"][src_idx]
    x0_known = torch.from_numpy(src).clone()
    x0_known[:, ~path_mask] = 0.0

    empirical = empirical_neighbours_a(ctx["fields"], src_idx, path_mask, ocean_np, n=n)

    members = []
    for k in range(n):
        seed_k = (seed + 1) * 100003 + k
        pred = mcg_infer_a(ctx["model"], ctx["diffusion"], x0_known, path_mask, land_np,
                           device=device, stride=10, step_size=0.04, seed=seed_k)
        members.append(pred)

    r_dir, r_mag, r_vec = three_correlations(empirical, members, ocean_np)
    cov = 100.0 * (path_mask & ocean_np).sum() / ocean_np.sum()
    return r_dir, r_mag, r_vec, float(cov)


# ---------------------------------------------------------------------------
# Model B: StreamDDPM direction model -- plain ancestral ensemble (no MCG,
# matches uncertainty_validation.py's own method: the model already
# conditions on the observations via `cond`)
# ---------------------------------------------------------------------------

def build_model_b(pickle_b, ddpm_root, device, path_steps):
    sys.path.insert(0, os.path.join(ddpm_root, "src"))
    sys.path.insert(0, os.path.join(ddpm_root, "scripts"))
    from stream_eval_lib import StreamEvalContext

    ctx = StreamEvalContext(pickle_path=pickle_b, device=device, path_steps=path_steps)
    print(f"[Model B] StreamDDPM direction model  pred_type={ctx.pred_type}  "
          f"cond_ch={ctx.cond_ch}  T={ctx.diffusion.T}  lags={ctx.lags}  "
          f"n_test={len(ctx.valid)}", flush=True)
    return ctx


def eval_seed_b(ctx, seed, n, device):
    from ddpm_library.stream.sampler import ensemble_infer

    src_idx = seed % len(ctx.valid)
    cond, target, path_mask, cov, f = ctx.frame_conditioning(src_idx, seed=seed)
    empirical = ctx.empirical_neighbours(src_idx, path_mask, n_emp=n,
                                         guard=48, min_sep=12, prior_weight=1.0)
    cond_t = cond if torch.is_tensor(cond) else torch.from_numpy(cond).float()

    members = ensemble_infer(ctx.model, ctx.diffusion, cond_t, ctx.land_np,
                             n_members=n, inference_steps=100, device=device,
                             base_seed=seed, pred_type=ctx.pred_type)

    r_dir, r_mag, r_vec = three_correlations(empirical, members, ctx.ocean_np)
    return r_dir, r_mag, r_vec, cov


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle_a", required=True)
    p.add_argument("--checkpoint_a", required=True)
    p.add_argument("--pickle_b", required=True)
    p.add_argument("--ddpm_root", required=True)
    p.add_argument("--n_seeds", type=int, default=50)
    p.add_argument("--n", type=int, default=10, help="ensemble / empirical-neighbour count")
    p.add_argument("--path_steps", type=int, default=90)
    p.add_argument("--out_dir", default="results/uncertainty_validation_pilot")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    seeds = SEEDS[:args.n_seeds]

    print(f"Device   : {device}")
    print(f"Seeds    : {len(seeds)} ({seeds[0]}..{seeds[-1]})")
    print(f"n        : {args.n}  (ensemble members / empirical neighbours)")
    print(f"path_steps: {args.path_steps}", flush=True)

    ctx_a = build_model_a(args.pickle_a, args.checkpoint_a, device)
    ctx_b = build_model_b(args.pickle_b, args.ddpm_root, device, args.path_steps)

    rows = []
    t_start = time.time()
    for k, seed in enumerate(seeds):
        t0 = time.time()
        ra_dir, ra_mag, ra_vec, cov_a = eval_seed_a(ctx_a, seed, args.n, args.path_steps, device)
        ta = time.time() - t0

        t0 = time.time()
        rb_dir, rb_mag, rb_vec, cov_b = eval_seed_b(ctx_b, seed, args.n, device)
        tb = time.time() - t0

        rows.append(dict(seed=seed,
                         r_dir_a=ra_dir, r_mag_a=ra_mag, r_vec_a=ra_vec, cov_a=cov_a, time_a_s=ta,
                         r_dir_b=rb_dir, r_mag_b=rb_mag, r_vec_b=rb_vec, cov_b=cov_b, time_b_s=tb))
        print(f"[{k + 1:3d}/{len(seeds)}] seed={seed:3d}  "
              f"A: r_dir={ra_dir:+.3f} r_mag={ra_mag:+.3f} r_vec={ra_vec:+.3f} ({ta:.1f}s)  |  "
              f"B: r_dir={rb_dir:+.3f} r_mag={rb_mag:+.3f} r_vec={rb_vec:+.3f} ({tb:.1f}s)",
              flush=True)

    total_time = time.time() - t_start

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def agg(key):
        vals = [r[key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Uncertainty calibration -- Model A (linear, MCG z=0.04 ensemble) "
                f"vs Model B (StreamDDPM direction, ancestral ensemble)\n")
        f.write(f"{len(seeds)} seeds, n={args.n} ensemble/neighbours, path_steps={args.path_steps}\n")
        f.write(f"Total wall time: {total_time / 60:.1f} min\n\n")
        for label, prefix in [("A (linear, MCG)", "a"), ("B (StreamDDPM, ancestral)", "b")]:
            md, sd = agg(f"r_dir_{prefix}")
            mm, sm = agg(f"r_mag_{prefix}")
            mv, sv = agg(f"r_vec_{prefix}")
            f.write(f"{label}\n")
            f.write(f"  r_dir (direction-only) : mean={md:+.3f}  std={sd:.3f}\n")
            f.write(f"  r_mag (magnitude-only) : mean={mm:+.3f}  std={sm:.3f}\n")
            f.write(f"  r_vec (mag + angle)    : mean={mv:+.3f}  std={sv:.3f}\n\n")
        f.write("Per-seed breakdown:\n")
        for r in rows:
            f.write(f"  seed {r['seed']:3d}: A(r_dir={r['r_dir_a']:+.3f} r_mag={r['r_mag_a']:+.3f} "
                    f"r_vec={r['r_vec_a']:+.3f})  B(r_dir={r['r_dir_b']:+.3f} r_mag={r['r_mag_b']:+.3f} "
                    f"r_vec={r['r_vec_b']:+.3f})\n")

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
