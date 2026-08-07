"""
uncertainty_validation_fixed90px.py
======================================
Same uncertainty-calibration process (MCG-linear, DPS-linear, StreamDDPM
full pipeline vs empirical spread), but with a FIXED-COVERAGE path
generator instead of a fixed-STEP-COUNT one: the biased random walk keeps
stepping until exactly N=90 DISTINCT ocean cells have been visited, so
every seed is guaranteed exactly 90 observed pixels (the previous runs used
n_steps=90, but revisits meant actual unique coverage ranged 64-90).

Since data.pickle and data_chrono_raw.pickle have byte-identical land
masks, ONE path is generated per seed and reused for both Model A
(MCG/DPS) and Model B (StreamDDPM) -- so all 3 methods see not just the
same PIXEL COUNT but the literal same set of 90 pixels for a given seed.

Usage (from /root/Repaint_vs_DPS/):
    python uncertainty_validation_fixed90px.py \
        --pickle_a /workspace/DiffusionSummer2026/data.pickle \
        --checkpoint_a /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \
        --pickle_b /root/stride_cond/data_chrono_raw.pickle \
        --ddpm_root /root/ddpm_library_min \
        --n_seeds 50 --n 10 --n_pixels 90 \
        --out_dir results/uncertainty_validation_fixed90px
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

SEEDS = list(range(0, 700, 7))


# ---------------------------------------------------------------------------
# Fixed-coverage path generator (directional-persistence walk, same recipe
# as biased_walk_path, but stops on UNIQUE-cell count rather than step count)
# ---------------------------------------------------------------------------

def biased_walk_path_fixed_coverage(land_mask, n_unique=90, seed=None,
                                    straight_bias=0.75, max_steps=200_000):
    rng = np.random.default_rng(seed)
    H, W = land_mask.shape
    ocean_cells = list(zip(*np.where(~land_mask)))
    if not ocean_cells:
        raise ValueError("No ocean cells found in land_mask.")
    if n_unique > len(ocean_cells):
        raise ValueError(f"n_unique={n_unique} exceeds total ocean cells={len(ocean_cells)}")

    start = ocean_cells[rng.integers(len(ocean_cells))]
    r, c = int(start[0]), int(start[1])

    path_mask = np.zeros((H, W), dtype=bool)
    path_mask[r, c] = True
    n_visited = 1

    all_dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    cur_dir = all_dirs[rng.integers(4)]
    visit_count = np.zeros((H, W), dtype=np.float32)
    visit_count[r, c] = 1.0

    steps = 0
    while n_visited < n_unique:
        steps += 1
        if steps > max_steps:
            raise RuntimeError(
                f"Could not reach {n_unique} unique cells within {max_steps} steps "
                f"(reached {n_visited}); region may be too small/enclosed for this seed.")

        valid = [(dr, dc) for dr, dc in all_dirs
                if 0 <= r + dr < H and 0 <= c + dc < W and not land_mask[r + dr, c + dc]]
        if not valid:
            raise RuntimeError(f"Walk trapped at ({r},{c}) after {n_visited} unique cells.")

        side = (1.0 - straight_bias) / 2.0
        weights = []
        for dr, dc in valid:
            dot = dr * cur_dir[0] + dc * cur_dir[1]
            if dot == 1:
                w = straight_bias
            elif dot == 0:
                w = side
            else:
                w = side * 0.05
            nr, nc = r + dr, c + dc
            novelty = 1.0 / (1.0 + visit_count[nr, nc])
            weights.append(w * novelty)

        weights = np.array(weights, dtype=float)
        weights /= weights.sum()
        idx = rng.choice(len(valid), p=weights)
        dr, dc = valid[idx]
        r, c = r + dr, c + dc
        cur_dir = (dr, dc)
        visit_count[r, c] += 1.0
        if not path_mask[r, c]:
            path_mask[r, c] = True
            n_visited += 1

    return path_mask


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
# Model A: linear Repaint -- MCG and DPS ensembles, shared path
# ---------------------------------------------------------------------------

def build_model_a(pickle_a, checkpoint_a, device):
    from dataset import OceanCurrentDataset
    from diffusion import DDPM
    from repaint_model import Repaint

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
               land_mask=land_mask_np, n_test=len(test_ds))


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


def eval_seed_a(ctx, seed, path_mask, n, device):
    land_np = ctx["land_mask"]; ocean_np = ~land_np
    src_idx = seed % ctx["n_test"]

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

    return dict(r_dir_mcg=r_dir_mcg, r_mag_mcg=r_mag_mcg, r_vec_mcg=r_vec_mcg,
               r_dir_dps=r_dir_dps, r_mag_dps=r_mag_dps, r_vec_dps=r_vec_dps,
               ground_truth=src.astype(np.float32),
               members_mcg=np.stack(members_mcg, axis=0).astype(np.float32),
               members_dps=np.stack(members_dps, axis=0).astype(np.float32))


# ---------------------------------------------------------------------------
# Model B: StreamDDPM -- full pipeline (direction ensemble + hetero
# magnitude fuse), same shared path
# ---------------------------------------------------------------------------

def build_model_b(pickle_b, ddpm_root, device):
    sys.path.insert(0, os.path.join(ddpm_root, "src"))
    sys.path.insert(0, os.path.join(ddpm_root, "scripts"))
    from stream_eval_lib import StreamEvalContext

    ctx = StreamEvalContext(pickle_path=pickle_b, device=device, path_steps=90)
    print(f"[Model B] StreamDDPM FULL pipeline  pred_type={ctx.pred_type}  "
          f"cond_ch={ctx.cond_ch}  T={ctx.diffusion.T}  lags={ctx.lags}  "
          f"n_test={len(ctx.valid)}  data_std={ctx.data_std:.5f}", flush=True)
    return ctx


def eval_seed_b(ctx, seed, path_mask, n, device):
    """Reimplements StreamEvalContext.frame_conditioning's cond-building with
    an externally supplied path_mask (bypassing its internal biased_walk_path
    call), so it uses the SAME 90-pixel path as Model A."""
    from ddpm_library.stream import (ensemble_infer, fuse_coupled, build_conditioning)

    src_idx = seed % len(ctx.valid)
    f = int(ctx.valid[src_idx])
    target = ctx.fields[f]
    priors = np.concatenate([ctx.fields[f - L] for L in ctx.lags], axis=0)
    cond = build_conditioning(target, path_mask, priors, ctx.land_np, ctx.geom,
                              legacy_obs=ctx._legacy_obs)
    cond_t = cond if torch.is_tensor(cond) else torch.from_numpy(cond).float()

    empirical = ctx.empirical_neighbours(src_idx, path_mask, n_emp=n,
                                         guard=48, min_sep=12, prior_weight=1.0)

    members = ensemble_infer(ctx.model, ctx.diffusion, cond_t, ctx.land_np,
                             n_members=n, inference_steps=100, device=device,
                             base_seed=seed, pred_type=ctx.pred_type)
    fused = fuse_coupled(members, cond_t, ctx.land_np,
                         ctx.het_net, ctx.hsm, ctx.hss, ctx.het_clip,
                         ctx.data_std, device)

    r_dir, r_mag, r_vec = three_correlations(empirical, fused, ctx.ocean_np)
    target_np = target if isinstance(target, np.ndarray) else target.cpu().numpy()
    return dict(r_dir=r_dir, r_mag=r_mag, r_vec=r_vec,
               ground_truth=target_np.astype(np.float32),
               members=np.stack(fused, axis=0).astype(np.float32))


# ---------------------------------------------------------------------------
# Model D: UnconstrainedStream -- same conditioning/backbone as StreamDDPM's
# direction model, but predicts (u,v) directly (no curl/stream-function, no
# divergence-free guarantee). Self-contained, no ddpm_library dependency.
# Reuses ctx_b's fields/lags/land_np/data_std/empirical_neighbours since it
# was trained on the same data_chrono_raw.pickle-orientation data.
# ---------------------------------------------------------------------------

def build_model_d(ckpt_path, unconstrained_dir, land_np, device, n_infer_steps=20):
    sys.path.insert(0, unconstrained_dir)
    from unconstrained_stream_predict import UnconstrainedStreamPredictor

    predictor = UnconstrainedStreamPredictor(ckpt_path, land_np, device=device,
                                             n_infer_steps=n_infer_steps)
    print(f"[Model D] UnconstrainedStream  cond_ch={predictor.cond_ch}  "
          f"data_std={predictor.data_std:.5f}  n_infer_steps={n_infer_steps}", flush=True)
    return predictor


def eval_seed_d(predictor, ctx_b, seed, path_mask, n, device):
    src_idx = seed % len(ctx_b.valid)
    f = int(ctx_b.valid[src_idx])
    target_std = ctx_b.fields[f]                                        # (2,H,W) standardized
    priors_std = np.concatenate([ctx_b.fields[f - L] for L in ctx_b.lags], axis=0)

    empirical = ctx_b.empirical_neighbours(src_idx, path_mask, n_emp=n,
                                           guard=48, min_sep=12, prior_weight=1.0)

    members = []
    for k in range(n):
        seed_k = (seed + 1) * 100003 + k
        mean_phys, _ = predictor.predict(target_std, path_mask, priors_std, seed=seed_k)
        members.append((mean_phys / predictor.data_std).astype(np.float32))  # back to standardized units

    r_dir, r_mag, r_vec = three_correlations(empirical, members, ctx_b.ocean_np)
    return dict(r_dir=r_dir, r_mag=r_mag, r_vec=r_vec,
               ground_truth=target_std.astype(np.float32),
               members=np.stack(members, axis=0).astype(np.float32))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle_a", required=True)
    p.add_argument("--checkpoint_a", required=True)
    p.add_argument("--pickle_b", required=True)
    p.add_argument("--ddpm_root", required=True)
    p.add_argument("--checkpoint_d", required=True)
    p.add_argument("--unconstrained_dir", required=True)
    p.add_argument("--d_infer_steps", type=int, default=20)
    p.add_argument("--n_seeds", type=int, default=50)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--n_pixels", type=int, default=90)
    p.add_argument("--out_dir", default="results/uncertainty_validation_fixed90px")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    seeds = SEEDS[:args.n_seeds]

    print(f"Device    : {device}")
    print(f"Seeds     : {len(seeds)} ({seeds[0]}..{seeds[-1]})")
    print(f"n         : {args.n}")
    print(f"n_pixels  : exactly {args.n_pixels} per seed (fixed coverage, shared across all 3 methods)",
          flush=True)

    ctx_a = build_model_a(args.pickle_a, args.checkpoint_a, device)
    ctx_b = build_model_b(args.pickle_b, args.ddpm_root, device)
    ctx_d = build_model_d(args.checkpoint_d, args.unconstrained_dir, ctx_b.land_np,
                          device, n_infer_steps=args.d_infer_steps)

    # land masks must match for a shared path to be valid
    assert ctx_a["land_mask"].shape == ctx_b.land_np.shape
    assert bool(np.array_equal(ctx_a["land_mask"], ctx_b.land_np)), \
        "land masks differ between pickle_a and pickle_b -- cannot share a single path"

    rows = []
    field_records = []
    t_start = time.time()
    for k, seed in enumerate(seeds):
        path_mask = biased_walk_path_fixed_coverage(
            ctx_a["land_mask"], n_unique=args.n_pixels, seed=seed, straight_bias=0.75)
        n_px = int(path_mask.sum())
        assert n_px == args.n_pixels

        t0 = time.time()
        ra = eval_seed_a(ctx_a, seed, path_mask, args.n, device)
        ta = time.time() - t0

        t0 = time.time()
        rb = eval_seed_b(ctx_b, seed, path_mask, args.n, device)
        tb = time.time() - t0

        t0 = time.time()
        rd = eval_seed_d(ctx_d, ctx_b, seed, path_mask, args.n, device)
        td = time.time() - t0

        rows.append(dict(seed=seed, n_pixels=n_px,
                         r_dir_mcg=ra["r_dir_mcg"], r_mag_mcg=ra["r_mag_mcg"], r_vec_mcg=ra["r_vec_mcg"],
                         r_dir_dps=ra["r_dir_dps"], r_mag_dps=ra["r_mag_dps"], r_vec_dps=ra["r_vec_dps"],
                         r_dir_b=rb["r_dir"], r_mag_b=rb["r_mag"], r_vec_b=rb["r_vec"],
                         r_dir_d=rd["r_dir"], r_mag_d=rd["r_mag"], r_vec_d=rd["r_vec"],
                         time_a_s=ta, time_b_s=tb, time_d_s=td))

        field_records.append(dict(
            seed=seed, path_mask=path_mask,
            ground_truth_a=ra["ground_truth"],
            predictions_mcg=ra["members_mcg"], predictions_dps=ra["members_dps"],
            ground_truth_b=rb["ground_truth"], predictions_b=rb["members"],
            ground_truth_d=rd["ground_truth"], predictions_d=rd["members"],
        ))

        print(f"[{k + 1:3d}/{len(seeds)}] seed={seed:3d} px={n_px}  "
              f"MCG: r_dir={ra['r_dir_mcg']:+.3f} r_mag={ra['r_mag_mcg']:+.3f} r_vec={ra['r_vec_mcg']:+.3f}  |  "
              f"DPS: r_dir={ra['r_dir_dps']:+.3f} r_mag={ra['r_mag_dps']:+.3f} r_vec={ra['r_vec_dps']:+.3f}  |  "
              f"B: r_dir={rb['r_dir']:+.3f} r_mag={rb['r_mag']:+.3f} r_vec={rb['r_vec']:+.3f}  |  "
              f"D: r_dir={rd['r_dir']:+.3f} r_mag={rd['r_mag']:+.3f} r_vec={rd['r_vec']:+.3f}  "
              f"({ta:.1f}s + {tb:.1f}s + {td:.1f}s)", flush=True)

    total_time = time.time() - t_start

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def agg(key):
        vals = [r[key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("Uncertainty calibration -- MCG-linear vs DPS-linear vs StreamDDPM (full pipeline) "
                "vs UnconstrainedStream\n")
        f.write(f"FIXED coverage: exactly {args.n_pixels} pixels every seed (all methods share the "
                f"SAME path, since data.pickle/data_chrono_raw.pickle land masks are identical)\n")
        f.write(f"{len(seeds)} seeds ({seeds[0]}..{seeds[-1]}), n={args.n}\n")
        f.write(f"UnconstrainedStream inference steps: {args.d_infer_steps} "
                f"(its own established default; others use 100)\n")
        f.write(f"Total wall time: {total_time / 60:.1f} min\n\n")
        for label, prefix in [("MCG-linear", "mcg"), ("DPS-linear", "dps")]:
            md, sd = agg(f"r_dir_{prefix}"); mm, sm = agg(f"r_mag_{prefix}"); mv, sv = agg(f"r_vec_{prefix}")
            f.write(f"{label}\n  r_dir: mean={md:+.3f} std={sd:.3f}\n"
                    f"  r_mag: mean={mm:+.3f} std={sm:.3f}\n  r_vec: mean={mv:+.3f} std={sv:.3f}\n\n")
        md, sd = agg("r_dir_b"); mm, sm = agg("r_mag_b"); mv, sv = agg("r_vec_b")
        f.write(f"StreamDDPM (full pipeline)\n  r_dir: mean={md:+.3f} std={sd:.3f}\n"
                f"  r_mag: mean={mm:+.3f} std={sm:.3f}\n  r_vec: mean={mv:+.3f} std={sv:.3f}\n\n")
        md, sd = agg("r_dir_d"); mm, sm = agg("r_mag_d"); mv, sv = agg("r_vec_d")
        f.write(f"UnconstrainedStream\n  r_dir: mean={md:+.3f} std={sd:.3f}\n"
                f"  r_mag: mean={mm:+.3f} std={sm:.3f}\n  r_vec: mean={mv:+.3f} std={sv:.3f}\n\n")
        f.write("Per-seed breakdown:\n")
        for r in rows:
            f.write(f"  seed {r['seed']:3d} (px={r['n_pixels']}): "
                    f"MCG(r_dir={r['r_dir_mcg']:+.3f} r_mag={r['r_mag_mcg']:+.3f} r_vec={r['r_vec_mcg']:+.3f})  "
                    f"DPS(r_dir={r['r_dir_dps']:+.3f} r_mag={r['r_mag_dps']:+.3f} r_vec={r['r_vec_dps']:+.3f})  "
                    f"B(r_dir={r['r_dir_b']:+.3f} r_mag={r['r_mag_b']:+.3f} r_vec={r['r_vec_b']:+.3f})  "
                    f"D(r_dir={r['r_dir_d']:+.3f} r_mag={r['r_mag_d']:+.3f} r_vec={r['r_vec_d']:+.3f})\n")

    fields_path = os.path.join(args.out_dir, "fields.pt")
    seeds_t = torch.tensor([fr["seed"] for fr in field_records], dtype=torch.long)
    data = dict(
        description=(
            "Per-seed raw fields for the fixed-90-pixel 4-method uncertainty run "
            f"({len(seeds)} seeds, n={args.n} ensemble members each, exactly "
            f"{args.n_pixels} pixels/seed). Shapes: ground_truth_* (S,2,H,W); "
            "path_mask (S,H,W) bool -- SHARED across all 4 methods (identical "
            "land masks between pickle_a/pickle_b); predictions_* (S,n,2,H,W). "
            "StreamDDPM predictions_b use the full fused pipeline (direction "
            "ensemble + heteroscedastic magnitude UNet). ground_truth_b and "
            "ground_truth_d are the SAME underlying frame (both from "
            "data_chrono_raw.pickle, standardized units); ground_truth_a is a "
            "separate dataset (data.pickle, physical m/s units, unconditional model)."
        ),
        seeds=seeds_t,
        path_mask=torch.from_numpy(np.stack([fr["path_mask"] for fr in field_records])),
        ground_truth_a=torch.from_numpy(np.stack([fr["ground_truth_a"] for fr in field_records])),
        predictions_mcg=torch.from_numpy(np.stack([fr["predictions_mcg"] for fr in field_records])),
        predictions_dps=torch.from_numpy(np.stack([fr["predictions_dps"] for fr in field_records])),
        ground_truth_b=torch.from_numpy(np.stack([fr["ground_truth_b"] for fr in field_records])),
        ground_truth_d=torch.from_numpy(np.stack([fr["ground_truth_d"] for fr in field_records])),
        predictions_d=torch.from_numpy(np.stack([fr["predictions_d"] for fr in field_records])),
        predictions_b=torch.from_numpy(np.stack([fr["predictions_b"] for fr in field_records])),
    )
    torch.save(data, fields_path)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {fields_path}  ({os.path.getsize(fields_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
