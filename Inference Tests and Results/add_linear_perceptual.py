"""
add_linear_perceptual.py
===========================
Adds "Linear-Perceptual" (Perceptual Loss/checkpoints_linear/best_model_linear.pt
-- the linear Repaint model retrained with a perceptual loss term computed via
best_model_autoencoder_finetuned.pt's encoder features) as a 5th/6th method to
the fixed-90px uncertainty run: same architecture as Model A (unconditional
Repaint, in_ch=2), same data.pickle, so it shares Model A's ground truth and
the SAME 90-pixel path per seed. Run with both MCG and DPS (z=0.04), matching
how Model A was treated.

Writes its own small output (linear_perceptual_results.csv /
linear_perceptual_fields.pt); a separate merge step splices these into the
existing 4-method results.csv / summary.txt / fields.pt.

Usage (from /root/Repaint_vs_DPS/):
    python add_linear_perceptual.py \
        --pickle_a /workspace/DiffusionSummer2026/data.pickle \
        --checkpoint_perceptual "/workspace/DiffusionSummer2026/Perceptual Loss/checkpoints_linear/best_model_linear.pt" \
        --n_seeds 50 --n 10 --n_pixels 90 \
        --out_dir results/uncertainty_validation_fixed90px_4methods
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

SEEDS = list(range(0, 700, 7))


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


def mcg_infer(model, diffusion, x0_known, path_mask, land_mask,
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


def dps_infer(model, diffusion, x0_known, path_mask, land_mask,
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


def build_model(pickle_a, checkpoint, device):
    from dataset import OceanCurrentDataset
    from diffusion import DDPM
    from repaint_model import Repaint

    test_ds = OceanCurrentDataset(pickle_a, split=2)
    land_mask_np = test_ds.land_mask.numpy()
    fields_np = test_ds.data.numpy()

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch = ckpt_args.get("base_ch", 64)
    time_dim = ckpt_args.get("time_dim", 256)
    T = ckpt_args.get("T", 1000)
    schedule = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std", 1.0)

    model = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    diffusion = DDPM(T=T, beta_schedule=schedule, device=device, noise_std=noise_std)
    print(f"[Linear-Perceptual] epoch={ckpt.get('epoch', '?')}  val_loss={ckpt.get('val_loss', float('nan')):.5f}  "
          f"perceptual_weight={ckpt.get('perceptual_weight')}  perceptual_ckpt={ckpt.get('perceptual_ckpt')}  "
          f"schedule={schedule}  noise_std={noise_std:.5f}  n_test={len(test_ds)}", flush=True)

    return dict(model=model, diffusion=diffusion, fields=fields_np,
               land_mask=land_mask_np, n_test=len(test_ds))


def eval_seed(ctx, seed, path_mask, n, device):
    land_np = ctx["land_mask"]; ocean_np = ~land_np
    src_idx = seed % ctx["n_test"]

    src = ctx["fields"][src_idx]
    x0_known = torch.from_numpy(src).clone()
    x0_known[:, ~path_mask] = 0.0

    empirical = empirical_neighbours_a(ctx["fields"], src_idx, path_mask, ocean_np, n=n)

    members_mcg, members_dps = [], []
    for k in range(n):
        seed_k = (seed + 1) * 100003 + k
        members_mcg.append(mcg_infer(ctx["model"], ctx["diffusion"], x0_known, path_mask,
                                     land_np, device=device, stride=10, step_size=0.04, seed=seed_k))
        members_dps.append(dps_infer(ctx["model"], ctx["diffusion"], x0_known, path_mask,
                                     land_np, device=device, stride=10, step_size=0.04, seed=seed_k))

    r_dir_mcg, r_mag_mcg, r_vec_mcg = three_correlations(empirical, members_mcg, ocean_np)
    r_dir_dps, r_mag_dps, r_vec_dps = three_correlations(empirical, members_dps, ocean_np)

    return dict(r_dir_mcg=r_dir_mcg, r_mag_mcg=r_mag_mcg, r_vec_mcg=r_vec_mcg,
               r_dir_dps=r_dir_dps, r_mag_dps=r_mag_dps, r_vec_dps=r_vec_dps,
               ground_truth=src.astype(np.float32),
               members_mcg=np.stack(members_mcg, axis=0).astype(np.float32),
               members_dps=np.stack(members_dps, axis=0).astype(np.float32))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle_a", required=True)
    p.add_argument("--checkpoint_perceptual", required=True)
    p.add_argument("--n_seeds", type=int, default=50)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--n_pixels", type=int, default=90)
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    seeds = SEEDS[:args.n_seeds]

    print(f"Device   : {device}")
    print(f"Seeds    : {len(seeds)} ({seeds[0]}..{seeds[-1]})")
    print(f"n        : {args.n}")
    print(f"n_pixels : exactly {args.n_pixels} per seed (same shared-path recipe as the 4-method run)",
          flush=True)

    ctx = build_model(args.pickle_a, args.checkpoint_perceptual, device)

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

        rows.append(dict(seed=seed,
                         r_dir_mcg_perc=r["r_dir_mcg"], r_mag_mcg_perc=r["r_mag_mcg"], r_vec_mcg_perc=r["r_vec_mcg"],
                         r_dir_dps_perc=r["r_dir_dps"], r_mag_dps_perc=r["r_mag_dps"], r_vec_dps_perc=r["r_vec_dps"],
                         time_perc_s=dt))
        field_records.append(dict(seed=seed, ground_truth_perc=r["ground_truth"],
                                  predictions_mcg_perc=r["members_mcg"], predictions_dps_perc=r["members_dps"]))

        print(f"[{k + 1:3d}/{len(seeds)}] seed={seed:3d} px={n_px}  "
              f"MCG: r_dir={r['r_dir_mcg']:+.3f} r_mag={r['r_mag_mcg']:+.3f} r_vec={r['r_vec_mcg']:+.3f}  |  "
              f"DPS: r_dir={r['r_dir_dps']:+.3f} r_mag={r['r_mag_dps']:+.3f} r_vec={r['r_vec_dps']:+.3f}  "
              f"({dt:.1f}s)", flush=True)

    total_time = time.time() - t_start

    csv_path = os.path.join(args.out_dir, "linear_perceptual_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def agg(key):
        vals = [r[key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    md, sd = agg("r_dir_mcg_perc"); mm, sm = agg("r_mag_mcg_perc"); mv, sv = agg("r_vec_mcg_perc")
    print(f"\nLinear-Perceptual MCG -- {len(seeds)} seeds, {total_time/60:.1f} min")
    print(f"  r_dir: mean={md:+.3f} std={sd:.3f}  r_mag: mean={mm:+.3f} std={sm:.3f}  r_vec: mean={mv:+.3f} std={sv:.3f}")
    md, sd = agg("r_dir_dps_perc"); mm, sm = agg("r_mag_dps_perc"); mv, sv = agg("r_vec_dps_perc")
    print(f"Linear-Perceptual DPS")
    print(f"  r_dir: mean={md:+.3f} std={sd:.3f}  r_mag: mean={mm:+.3f} std={sm:.3f}  r_vec: mean={mv:+.3f} std={sv:.3f}")

    fields_path = os.path.join(args.out_dir, "linear_perceptual_fields.pt")
    data = dict(
        seeds=torch.tensor([fr["seed"] for fr in field_records], dtype=torch.long),
        ground_truth_perc=torch.from_numpy(np.stack([fr["ground_truth_perc"] for fr in field_records])),
        predictions_mcg_perc=torch.from_numpy(np.stack([fr["predictions_mcg_perc"] for fr in field_records])),
        predictions_dps_perc=torch.from_numpy(np.stack([fr["predictions_dps_perc"] for fr in field_records])),
    )
    torch.save(data, fields_path)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {fields_path}  ({os.path.getsize(fields_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
