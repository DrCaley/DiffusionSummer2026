"""
uncertainty_validation_3methods_savefields.py
================================================
Same uncertainty-calibration process as uncertainty_validation_pilot.py /
uncertainty_validation_dps.py (does ensemble spread match the REAL/empirical
data-manifold spread?), now consolidating all 3 methods tested so far into
one run, on 50 NEW seeds (the second block of 50 in the established
SEEDS=range(0,700,7) list -- seeds 350..693, not overlapping the first-50
runs already done):

  1. MCG-linear   -- Model A, MCG z=0.04 ensemble (gradient + hard re-noise merge)
  2. DPS-linear   -- Model A, DPS z=0.04 ensemble (gradient guidance only)
  3. StreamDDPM   -- Model B, plain ancestral ensemble (no guidance -- the
                     model already conditions on the observations)

MCG-linear and DPS-linear share the SAME path_mask, ground truth, and
per-member noise seed for a fair paired comparison (only the guidance
style differs); the empirical-neighbour set is computed once per seed for
Model A and reused for both.

In addition to the r_dir/r_mag/r_vec scalar metrics, this run saves the RAW
per-seed data (ground truth field, sampled path mask, and every ensemble
member's predicted field) to a single fields.pt, since the two previous
runs only kept the derived correlations.

Usage (from /root/Repaint_vs_DPS/):
    python uncertainty_validation_3methods_savefields.py \
        --pickle_a /workspace/DiffusionSummer2026/data.pickle \
        --checkpoint_a /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \
        --pickle_b /root/stride_cond/data_chrono_raw.pickle \
        --ddpm_root /root/ddpm_library_min \
        --n_seeds 50 --n 10 --path_steps 90 \
        --out_dir results/uncertainty_validation_3methods_50newseeds
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

SEEDS = list(range(0, 700, 7))          # full 100-seed convention
NEW_SEEDS = SEEDS[50:100]               # second block of 50: 350..693


# ---------------------------------------------------------------------------
# Shared metric helpers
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
# Model A: linear Repaint (unconditional) -- MCG and DPS ensembles share
# the same path/ground-truth/noise-seed sequence for a fair paired test
# ---------------------------------------------------------------------------

def build_model_a(pickle_a, checkpoint_a, device):
    from dataset import OceanCurrentDataset
    from diffusion import DDPM
    from repaint_model import Repaint
    from repaint_infer import biased_walk_path

    test_ds = OceanCurrentDataset(pickle_a, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    fields_np = test_ds.data.numpy()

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


def dps_infer_a(model, diffusion, x0_known, path_mask, land_mask,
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
            xt_next = diffusion.p_sample_step(model, xt_in.detach(), t_int, t_prev_int)
            norm = norm_sq.sqrt().item() + 1e-8
            xt_next = xt_next - (step_size / norm) * grad.detach()
            xt = xt_next * ocean_t

    return xt.squeeze(0).cpu().numpy()


def empirical_neighbours_a(fields_np, src_idx, path_mask, ocean_np, n=10):
    known = path_mask & ocean_np
    src = fields_np[src_idx]
    obs_src = src[:, known]
    obs_all = fields_np[:, :, known]
    npath = max(int(known.sum()), 1)
    dist = ((obs_all - obs_src[None]) ** 2).sum(axis=(1, 2)) / (2 * npath)
    dist[src_idx] = np.inf
    order = np.argsort(dist)[: n - 1]
    return [src] + [fields_np[p] for p in order]


def eval_seed_a(ctx, seed, n, path_steps, device):
    """Runs MCG and DPS ensembles for Model A on the SAME path/ground-truth/
    per-member noise seeds. Returns metrics for both + raw field data."""
    land_np = ctx["land_mask"]; ocean_np = ~land_np
    src_idx = seed % ctx["n_test"]
    path_mask = ctx["biased_walk_path"](land_np, n_steps=path_steps, seed=seed)

    src = ctx["fields"][src_idx]
    x0_known = torch.from_numpy(src).clone()
    x0_known[:, ~path_mask] = 0.0

    empirical = empirical_neighbours_a(ctx["fields"], src_idx, path_mask, ocean_np, n=n)

    members_mcg, members_dps = [], []
    for k in range(n):
        seed_k = (seed + 1) * 100003 + k
        members_mcg.append(mcg_infer_a(ctx["model"], ctx["diffusion"], x0_known, path_mask,
                                       land_np, device=device, stride=10, step_size=0.04, seed=seed_k))
        members_dps.append(dps_infer_a(ctx["model"], ctx["diffusion"], x0_known, path_mask,
                                       land_np, device=device, stride=10, step_size=0.04, seed=seed_k))

    r_dir_mcg, r_mag_mcg, r_vec_mcg = three_correlations(empirical, members_mcg, ocean_np)
    r_dir_dps, r_mag_dps, r_vec_dps = three_correlations(empirical, members_dps, ocean_np)
    cov = 100.0 * (path_mask & ocean_np).sum() / ocean_np.sum()

    return dict(
        r_dir_mcg=r_dir_mcg, r_mag_mcg=r_mag_mcg, r_vec_mcg=r_vec_mcg,
        r_dir_dps=r_dir_dps, r_mag_dps=r_mag_dps, r_vec_dps=r_vec_dps,
        cov=float(cov),
        ground_truth=src.astype(np.float32),
        path_mask=path_mask,
        members_mcg=np.stack(members_mcg, axis=0).astype(np.float32),
        members_dps=np.stack(members_dps, axis=0).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Model B: StreamDDPM direction model -- plain ancestral ensemble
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
    target_np = target if isinstance(target, np.ndarray) else target.cpu().numpy()

    return dict(
        r_dir=r_dir, r_mag=r_mag, r_vec=r_vec, cov=cov,
        ground_truth=target_np.astype(np.float32),
        path_mask=np.asarray(path_mask, dtype=bool),
        members=np.stack(members, axis=0).astype(np.float32),
    )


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
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--path_steps", type=int, default=90)
    p.add_argument("--out_dir", default="results/uncertainty_validation_3methods_50newseeds")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    seeds = NEW_SEEDS[:args.n_seeds]

    print(f"Device   : {device}")
    print(f"Seeds    : {len(seeds)} ({seeds[0]}..{seeds[-1]})  -- new block, no overlap with prior 50")
    print(f"n        : {args.n}")
    print(f"path_steps: {args.path_steps}")
    print(f"Methods  : MCG-linear, DPS-linear, StreamDDPM (ancestral)", flush=True)

    ctx_a = build_model_a(args.pickle_a, args.checkpoint_a, device)
    ctx_b = build_model_b(args.pickle_b, args.ddpm_root, device, args.path_steps)

    rows = []
    field_records = []  # one dict per seed, holding raw arrays for all 3 methods
    t_start = time.time()

    for k, seed in enumerate(seeds):
        t0 = time.time()
        ra = eval_seed_a(ctx_a, seed, args.n, args.path_steps, device)
        ta = time.time() - t0

        t0 = time.time()
        rb = eval_seed_b(ctx_b, seed, args.n, device)
        tb = time.time() - t0

        rows.append(dict(
            seed=seed,
            r_dir_mcg=ra["r_dir_mcg"], r_mag_mcg=ra["r_mag_mcg"], r_vec_mcg=ra["r_vec_mcg"],
            r_dir_dps=ra["r_dir_dps"], r_mag_dps=ra["r_mag_dps"], r_vec_dps=ra["r_vec_dps"],
            cov_a=ra["cov"], time_a_s=ta,
            r_dir_b=rb["r_dir"], r_mag_b=rb["r_mag"], r_vec_b=rb["r_vec"],
            cov_b=rb["cov"], time_b_s=tb,
        ))

        field_records.append(dict(
            seed=seed,
            ground_truth_a=ra["ground_truth"], path_mask_a=ra["path_mask"],
            predictions_mcg=ra["members_mcg"], predictions_dps=ra["members_dps"],
            ground_truth_b=rb["ground_truth"], path_mask_b=rb["path_mask"],
            predictions_b=rb["members"],
        ))

        print(f"[{k + 1:3d}/{len(seeds)}] seed={seed:3d}  "
              f"MCG: r_dir={ra['r_dir_mcg']:+.3f} r_mag={ra['r_mag_mcg']:+.3f} r_vec={ra['r_vec_mcg']:+.3f}  |  "
              f"DPS: r_dir={ra['r_dir_dps']:+.3f} r_mag={ra['r_mag_dps']:+.3f} r_vec={ra['r_vec_dps']:+.3f}  |  "
              f"B: r_dir={rb['r_dir']:+.3f} r_mag={rb['r_mag']:+.3f} r_vec={rb['r_vec']:+.3f}  "
              f"({ta:.1f}s + {tb:.1f}s)", flush=True)

    total_time = time.time() - t_start

    # ---- scalar metrics (small, human-readable) ----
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
        f.write("Uncertainty calibration -- MCG-linear vs DPS-linear vs StreamDDPM (ancestral)\n")
        f.write(f"{len(seeds)} seeds ({seeds[0]}..{seeds[-1]}, new block), n={args.n}, "
                f"path_steps={args.path_steps}\n")
        f.write(f"Total wall time: {total_time / 60:.1f} min\n\n")
        for label, prefix in [("MCG-linear", "mcg"), ("DPS-linear", "dps")]:
            md, sd = agg(f"r_dir_{prefix}"); mm, sm = agg(f"r_mag_{prefix}"); mv, sv = agg(f"r_vec_{prefix}")
            f.write(f"{label}\n  r_dir: mean={md:+.3f} std={sd:.3f}\n"
                    f"  r_mag: mean={mm:+.3f} std={sm:.3f}\n  r_vec: mean={mv:+.3f} std={sv:.3f}\n\n")
        md, sd = agg("r_dir_b"); mm, sm = agg("r_mag_b"); mv, sv = agg("r_vec_b")
        f.write(f"StreamDDPM (ancestral)\n  r_dir: mean={md:+.3f} std={sd:.3f}\n"
                f"  r_mag: mean={mm:+.3f} std={sm:.3f}\n  r_vec: mean={mv:+.3f} std={sv:.3f}\n\n")
        f.write("Per-seed breakdown:\n")
        for r in rows:
            f.write(f"  seed {r['seed']:3d}: "
                    f"MCG(r_dir={r['r_dir_mcg']:+.3f} r_mag={r['r_mag_mcg']:+.3f} r_vec={r['r_vec_mcg']:+.3f})  "
                    f"DPS(r_dir={r['r_dir_dps']:+.3f} r_mag={r['r_mag_dps']:+.3f} r_vec={r['r_vec_dps']:+.3f})  "
                    f"B(r_dir={r['r_dir_b']:+.3f} r_mag={r['r_mag_b']:+.3f} r_vec={r['r_vec_b']:+.3f})\n")

    # ---- raw fields: ground truth, path masks, every ensemble prediction ----
    fields_path = os.path.join(args.out_dir, "fields.pt")
    seeds_t = torch.tensor([fr["seed"] for fr in field_records], dtype=torch.long)
    data = dict(
        description=(
            "Per-seed raw fields for the 3-method uncertainty-calibration run "
            f"({len(seeds)} new seeds, n={args.n} ensemble members each). "
            "Shapes: ground_truth_* (S,2,H,W); path_mask_* (S,H,W) bool; "
            "predictions_* (S,n,2,H,W). MCG-linear and DPS-linear share the "
            "same ground_truth_a/path_mask_a (same seed, same dataset)."
        ),
        seeds=seeds_t,
        ground_truth_a=torch.from_numpy(np.stack([fr["ground_truth_a"] for fr in field_records])),
        path_mask_a=torch.from_numpy(np.stack([fr["path_mask_a"] for fr in field_records])),
        predictions_mcg=torch.from_numpy(np.stack([fr["predictions_mcg"] for fr in field_records])),
        predictions_dps=torch.from_numpy(np.stack([fr["predictions_dps"] for fr in field_records])),
        ground_truth_b=torch.from_numpy(np.stack([fr["ground_truth_b"] for fr in field_records])),
        path_mask_b=torch.from_numpy(np.stack([fr["path_mask_b"] for fr in field_records])),
        predictions_b=torch.from_numpy(np.stack([fr["predictions_b"] for fr in field_records])),
    )
    torch.save(data, fields_path)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {fields_path}  ({os.path.getsize(fields_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
