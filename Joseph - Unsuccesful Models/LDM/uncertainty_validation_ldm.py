"""
uncertainty_validation_ldm.py
================================
Same uncertainty-calibration + RMSE process used for the master comparison
table (100 seeds, exactly 90 shared pixels, n=10 ensemble, z=0.04), applied
to the Latent Diffusion Model (VAE + diffusion in a 4x24x12 latent space,
not pixel space -- see LDM/vae_model.py, LDM/latent_unet.py).

DPS: exactly LDM/batch_rmse_ldm.py's existing latent_dps_infer -- gradient
guidance backpropagated through the VAE decoder, no hard merge. Turned into
an n=10 ensemble here (different noise seed per member).

MCG: DPS doesn't have a spatially-meaningful "hard merge" equivalent in
latent space (each latent element has no 1:1 pixel correspondence at this
resolution). Implemented the standard latent-diffusion-inpainting trick
instead (used in Blended Latent Diffusion / latent RePaint): after computing
the clean Tweedie estimate x0_hat (decoded), hard-replace the known pixels
with the TRUE observation in PIXEL space, re-encode that merged clean field
back to a latent (mu, deterministic), then forward-diffuse (q_sample) that
merged latent up to the t_prev noise level to continue the chain -- this is
the "manifold projection" analogue: exact known-pixel replacement, done in
the space where "known/unknown" is spatially meaningful, then returned to
the correct noise level for the next latent-diffusion step.

Same land mask / dataset (data.pickle) as Model A, so this run shares the
exact same 90-pixel path per seed and can use the same empirical-neighbour
search.

Usage (from /root/ldm/):
    python uncertainty_validation_ldm.py \
        --pickle /workspace/DiffusionSummer2026/data.pickle \
        --vae_ckpt checkpoints_vae/best_vae.pt \
        --ldm_ckpt checkpoints_ldm/best_latent_ddpm.pt \
        --n_seeds 100 --n 10 --n_pixels 90 \
        --out_dir results/uncertainty_validation_ldm_100seeds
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

SEEDS = list(range(0, 700, 7))  # 100 seeds: 0, 7, 14, ..., 693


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


def rmse_ocean(pred, true, ocean_mask):
    return float(np.sqrt(np.mean((pred[:, ocean_mask] - true[:, ocean_mask]) ** 2)))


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


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def build_model(pickle_path, vae_ckpt, ldm_ckpt, device):
    from dataset import OceanCurrentDataset
    from diffusion import DDPM
    from vae_model import OceanVAE
    from latent_unet import LatentUNet

    test_ds = OceanCurrentDataset(pickle_path, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    fields_np = test_ds.data.numpy()

    vae_ck = torch.load(vae_ckpt, map_location=device, weights_only=False)
    vae_args = vae_ck.get("args", {})
    vae = OceanVAE(c_lat=vae_args.get("c_lat", 4), base_ch=vae_args.get("base_ch", 32)).to(device)
    vae.load_state_dict(vae_ck["model"])
    vae.eval()

    ldm_ck = torch.load(ldm_ckpt, map_location=device, weights_only=False)
    ldm_args = ldm_ck.get("args", {})
    c_lat = ldm_ck.get("c_lat", vae.c_lat)
    noise_std = ldm_ck.get("noise_std", 1.0)
    latent_model = LatentUNet(in_ch=c_lat, base_ch=ldm_args.get("base_ch", 64),
                              time_dim=ldm_args.get("time_dim", 256)).to(device)
    latent_model.load_state_dict(ldm_ck["model"])
    latent_model.eval()

    diffusion = DDPM(T=ldm_args.get("T", 1000), beta_schedule=ldm_args.get("schedule", "linear"),
                     device=device, noise_std=noise_std)

    print(f"[LDM] VAE c_lat={vae.c_lat} base_ch={vae.base_ch}  latent_shape={vae.latent_shape}")
    print(f"[LDM] LatentUNet epoch={ldm_ck.get('epoch','?')}  T={diffusion.T}  "
          f"schedule={ldm_args.get('schedule','linear')}  noise_std={noise_std:.5f}  "
          f"n_test={len(test_ds)}", flush=True)

    return dict(vae=vae, latent_model=latent_model, diffusion=diffusion,
               fields=fields_np, land_mask=land_mask_np, n_test=len(test_ds))


# ---------------------------------------------------------------------------
# DPS: exactly batch_rmse_ldm.py's latent_dps_infer, seeded per-member
# ---------------------------------------------------------------------------

def dps_infer(vae, latent_model, diffusion, x0_obs, path_mask, land_mask,
             device="cpu", stride=10, step_size=0.04, seed=0):
    H, W = land_mask.shape
    x0_obs_t = x0_obs.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    ocean_t = 1.0 - torch.from_numpy(land_mask).float().to(device)[None, None]

    C, Hl, Wl = vae.latent_shape
    torch.manual_seed(seed)
    zt = torch.randn(1, C, Hl, Wl, device=device) * diffusion.noise_std

    timesteps = list(range(0, diffusion.T, stride))
    for i in reversed(range(len(timesteps))):
        t_int = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        zt_in = zt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        eps_pred = latent_model(zt_in, t_vec)
        ab = diffusion.alpha_bar[t_int]
        z0_hat = (zt_in - (1.0 - ab).sqrt() * eps_pred) / ab.sqrt()
        z0_hat = z0_hat.clamp(-5.0, 5.0)

        x0_hat = vae.decode(z0_hat, orig_H=H, orig_W=W) * ocean_t

        residual = known_t * (x0_hat - x0_obs_t)
        norm_sq = (residual ** 2).sum()
        grad = torch.autograd.grad(norm_sq, zt_in)[0]

        with torch.no_grad():
            zt_next = diffusion.p_sample_step(latent_model, zt_in.detach(), t_int, t_prev_int)
            norm = norm_sq.sqrt().item() + 1e-8
            zt_next = zt_next - (step_size / norm) * grad.detach()

        zt = zt_next

    with torch.no_grad():
        x0_final = vae.decode(zt, orig_H=H, orig_W=W) * ocean_t
    return x0_final.squeeze(0).cpu().numpy()


# ---------------------------------------------------------------------------
# MCG: pixel-space hard merge (known pixels = TRUE obs) on the Tweedie
# estimate, re-encode, forward-diffuse back to t_prev -- see module docstring
# ---------------------------------------------------------------------------

def mcg_infer(vae, latent_model, diffusion, x0_obs, path_mask, land_mask,
             device="cpu", stride=10, step_size=0.04, seed=0):
    H, W = land_mask.shape
    x0_obs_t = x0_obs.unsqueeze(0).to(device)
    known_t = torch.from_numpy(path_mask).float().to(device)[None, None]
    ocean_t = 1.0 - torch.from_numpy(land_mask).float().to(device)[None, None]

    C, Hl, Wl = vae.latent_shape
    torch.manual_seed(seed)
    zt = torch.randn(1, C, Hl, Wl, device=device) * diffusion.noise_std

    timesteps = list(range(0, diffusion.T, stride))
    for i in reversed(range(len(timesteps))):
        t_int = timesteps[i]
        t_prev_int = timesteps[i - 1] if i > 0 else 0

        zt_in = zt.detach().requires_grad_(True)
        t_vec = torch.full((1,), t_int, device=device, dtype=torch.long)

        eps_pred = latent_model(zt_in, t_vec)
        ab = diffusion.alpha_bar[t_int]
        z0_hat = (zt_in - (1.0 - ab).sqrt() * eps_pred) / ab.sqrt()
        z0_hat = z0_hat.clamp(-5.0, 5.0)

        x0_hat = vae.decode(z0_hat, orig_H=H, orig_W=W) * ocean_t

        residual = known_t * (x0_hat - x0_obs_t)
        norm_sq = (residual ** 2).sum()
        grad = torch.autograd.grad(norm_sq, zt_in)[0]

        with torch.no_grad():
            # gradient-corrected ancestral step for the UNKNOWN-region signal
            zt_unknown = diffusion.p_sample_step(latent_model, zt_in.detach(), t_int, t_prev_int)
            norm = norm_sq.sqrt().item() + 1e-8
            zt_unknown = zt_unknown - (step_size / norm) * grad.detach()

            # manifold projection: hard-replace KNOWN pixels with the true
            # observation in pixel space (using the clean Tweedie estimate,
            # not the noisy zt) -- then re-encode + re-noise to the correct
            # level so the chain continues from a properly-calibrated latent
            x0_merged = known_t * x0_obs_t + (1.0 - known_t) * x0_hat
            x0_merged = x0_merged * ocean_t
            mu_merged, _ = vae.encode(x0_merged)

            if t_prev_int > 0:
                t_prev_t = torch.full((1,), t_prev_int, device=device, dtype=torch.long)
                z_known_noisy, _ = diffusion.q_sample(mu_merged, t_prev_t)
            else:
                z_known_noisy = mu_merged

            zt = z_known_noisy

    with torch.no_grad():
        x0_final = vae.decode(zt, orig_H=H, orig_W=W) * ocean_t
    return x0_final.squeeze(0).cpu().numpy()


# ---------------------------------------------------------------------------
# Per-seed evaluation
# ---------------------------------------------------------------------------

def eval_seed(ctx, seed, path_mask, n, device):
    land_np = ctx["land_mask"]; ocean_np = ~land_np
    src_idx = seed % ctx["n_test"]
    src = ctx["fields"][src_idx]

    x0_obs = torch.from_numpy(src).clone()
    x0_obs[:, ~path_mask] = 0.0

    empirical = empirical_neighbours_a(ctx["fields"], src_idx, path_mask, ocean_np, n=n)

    members_mcg, members_dps = [], []
    for k in range(n):
        seed_k = (seed + 1) * 100003 + k
        members_mcg.append(mcg_infer(ctx["vae"], ctx["latent_model"], ctx["diffusion"],
                                     x0_obs, path_mask, land_np, device=device,
                                     stride=10, step_size=0.04, seed=seed_k))
        members_dps.append(dps_infer(ctx["vae"], ctx["latent_model"], ctx["diffusion"],
                                     x0_obs, path_mask, land_np, device=device,
                                     stride=10, step_size=0.04, seed=seed_k))

    r_dir_mcg, r_mag_mcg, r_vec_mcg = three_correlations(empirical, members_mcg, ocean_np)
    r_dir_dps, r_mag_dps, r_vec_dps = three_correlations(empirical, members_dps, ocean_np)

    mean_mcg = np.mean(members_mcg, axis=0)
    mean_dps = np.mean(members_dps, axis=0)
    rmse_mcg = rmse_ocean(mean_mcg, src, ocean_np)
    rmse_dps = rmse_ocean(mean_dps, src, ocean_np)

    return dict(r_dir_mcg=r_dir_mcg, r_mag_mcg=r_mag_mcg, r_vec_mcg=r_vec_mcg,
               r_dir_dps=r_dir_dps, r_mag_dps=r_mag_dps, r_vec_dps=r_vec_dps,
               rmse_mcg=rmse_mcg, rmse_dps=rmse_dps,
               ground_truth=src.astype(np.float32),
               members_mcg=np.stack(members_mcg, axis=0).astype(np.float32),
               members_dps=np.stack(members_dps, axis=0).astype(np.float32))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", required=True)
    p.add_argument("--vae_ckpt", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--n_seeds", type=int, default=100)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--n_pixels", type=int, default=90)
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    seeds = SEEDS[:args.n_seeds]

    print(f"Device    : {device}")
    print(f"Seeds     : {len(seeds)} ({seeds[0]}..{seeds[-1]})")
    print(f"n         : {args.n}")
    print(f"n_pixels  : exactly {args.n_pixels} per seed", flush=True)

    ctx = build_model(args.pickle, args.vae_ckpt, args.ldm_ckpt, device)

    rows = []
    field_records = []
    t_start = time.time()
    for k, seed in enumerate(seeds):
        path_mask = biased_walk_path_fixed_coverage(
            ctx["land_mask"], n_unique=args.n_pixels, seed=seed, straight_bias=0.75)
        n_px = int(path_mask.sum())
        assert n_px == args.n_pixels

        t0 = time.time()
        r = eval_seed(ctx, seed, path_mask, args.n, device)
        dt = time.time() - t0

        rows.append(dict(seed=seed, n_pixels=n_px,
                         r_dir_mcg=r["r_dir_mcg"], r_mag_mcg=r["r_mag_mcg"], r_vec_mcg=r["r_vec_mcg"],
                         r_dir_dps=r["r_dir_dps"], r_mag_dps=r["r_mag_dps"], r_vec_dps=r["r_vec_dps"],
                         rmse_mcg=r["rmse_mcg"], rmse_dps=r["rmse_dps"], time_s=dt))
        field_records.append(dict(seed=seed, path_mask=path_mask,
                                  ground_truth=r["ground_truth"],
                                  predictions_mcg=r["members_mcg"], predictions_dps=r["members_dps"]))

        print(f"[{k + 1:3d}/{len(seeds)}] seed={seed:3d} px={n_px}  "
              f"MCG: r_dir={r['r_dir_mcg']:+.3f} r_mag={r['r_mag_mcg']:+.3f} r_vec={r['r_vec_mcg']:+.3f} "
              f"rmse={r['rmse_mcg']:.4f}  |  "
              f"DPS: r_dir={r['r_dir_dps']:+.3f} r_mag={r['r_mag_dps']:+.3f} r_vec={r['r_vec_dps']:+.3f} "
              f"rmse={r['rmse_dps']:.4f}  ({dt:.1f}s)", flush=True)

    total_time = time.time() - t_start

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def agg(key):
        vals = [r[key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals)), float(np.min(vals)), float(np.max(vals))

    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("Uncertainty calibration + RMSE -- LDM (latent diffusion), MCG/DPS z=0.04\n")
        f.write(f"{len(seeds)} seeds ({seeds[0]}..{seeds[-1]}), n={args.n}, exactly {args.n_pixels} pixels/seed\n")
        f.write(f"Total wall time: {total_time / 60:.1f} min\n\n")
        for label, prefix in [("MCG", "mcg"), ("DPS", "dps")]:
            md, sd, _, _ = agg(f"r_dir_{prefix}")
            mm, sm, _, _ = agg(f"r_mag_{prefix}")
            mv, sv, _, _ = agg(f"r_vec_{prefix}")
            rm, rs, rmin, rmax = agg(f"rmse_{prefix}")
            f.write(f"{label}-LDM\n")
            f.write(f"  r_dir: mean={md:+.3f} std={sd:.3f}\n")
            f.write(f"  r_mag: mean={mm:+.3f} std={sm:.3f}\n")
            f.write(f"  r_vec: mean={mv:+.3f} std={sv:.3f}\n")
            f.write(f"  RMSE : mean={rm:.4f} std={rs:.4f} min={rmin:.4f} max={rmax:.4f}\n\n")
        f.write("Per-seed breakdown:\n")
        for r in rows:
            f.write(f"  seed {r['seed']:3d} (px={r['n_pixels']}): "
                    f"MCG(r_dir={r['r_dir_mcg']:+.3f} r_mag={r['r_mag_mcg']:+.3f} r_vec={r['r_vec_mcg']:+.3f} rmse={r['rmse_mcg']:.4f})  "
                    f"DPS(r_dir={r['r_dir_dps']:+.3f} r_mag={r['r_mag_dps']:+.3f} r_vec={r['r_vec_dps']:+.3f} rmse={r['rmse_dps']:.4f})\n")

    fields_path = os.path.join(args.out_dir, "fields.pt")
    seeds_t = torch.tensor([fr["seed"] for fr in field_records], dtype=torch.long)
    data = dict(
        description=(f"Per-seed raw fields, LDM (latent diffusion), {len(seeds)} seeds, "
                    f"n={args.n} ensemble members, exactly {args.n_pixels} pixels/seed."),
        seeds=seeds_t,
        path_mask=torch.from_numpy(np.stack([fr["path_mask"] for fr in field_records])),
        ground_truth=torch.from_numpy(np.stack([fr["ground_truth"] for fr in field_records])),
        predictions_mcg=torch.from_numpy(np.stack([fr["predictions_mcg"] for fr in field_records])),
        predictions_dps=torch.from_numpy(np.stack([fr["predictions_dps"] for fr in field_records])),
    )
    torch.save(data, fields_path)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {fields_path}  ({os.path.getsize(fields_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
