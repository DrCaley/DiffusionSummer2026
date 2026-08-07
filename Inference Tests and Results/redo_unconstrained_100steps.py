"""
redo_unconstrained_100steps.py
=================================
Recomputes ONLY Model D (UnconstrainedStream) at 100 inference steps
(compute-matched with the other methods) instead of its own established
default of 20. Same 50 seeds, same shared fixed-90-pixel path (regenerated
identically -- same seed, same land mask, same algorithm).

Writes its own small output (d_100steps_results.csv / d_100steps_fields.pt);
a separate merge step splices these into the existing 4-method
results.csv / summary.txt / fields.pt, replacing only Model D's data.

Usage (from /root/Repaint_vs_DPS/):
    python redo_unconstrained_100steps.py \
        --pickle_b /root/stride_cond/data_chrono_raw.pickle \
        --checkpoint_d /root/Repaint_vs_DPS/unconstrained_stream/unconstrained_stream_best.pt \
        --unconstrained_dir /root/Repaint_vs_DPS/unconstrained_stream \
        --n_seeds 50 --n 10 --n_pixels 90 --d_infer_steps 100 \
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


def build_model_b_ctx(pickle_b, ddpm_root, device):
    sys.path.insert(0, os.path.join(ddpm_root, "src"))
    sys.path.insert(0, os.path.join(ddpm_root, "scripts"))
    from stream_eval_lib import StreamEvalContext
    ctx = StreamEvalContext(pickle_path=pickle_b, device=device, path_steps=90)
    print(f"[dataset] n_test={len(ctx.valid)}  data_std={ctx.data_std:.5f}", flush=True)
    return ctx


def build_model_d(ckpt_path, unconstrained_dir, land_np, device, n_infer_steps):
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
    target_std = ctx_b.fields[f]
    priors_std = np.concatenate([ctx_b.fields[f - L] for L in ctx_b.lags], axis=0)

    empirical = ctx_b.empirical_neighbours(src_idx, path_mask, n_emp=n,
                                           guard=48, min_sep=12, prior_weight=1.0)

    members = []
    for k in range(n):
        seed_k = (seed + 1) * 100003 + k
        mean_phys, _ = predictor.predict(target_std, path_mask, priors_std, seed=seed_k)
        members.append((mean_phys / predictor.data_std).astype(np.float32))

    r_dir, r_mag, r_vec = three_correlations(empirical, members, ctx_b.ocean_np)
    return dict(r_dir=r_dir, r_mag=r_mag, r_vec=r_vec,
               ground_truth=target_std.astype(np.float32),
               members=np.stack(members, axis=0).astype(np.float32))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle_b", required=True)
    p.add_argument("--checkpoint_d", required=True)
    p.add_argument("--unconstrained_dir", required=True)
    p.add_argument("--n_seeds", type=int, default=50)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--n_pixels", type=int, default=90)
    p.add_argument("--d_infer_steps", type=int, default=100)
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    seeds = SEEDS[:args.n_seeds]

    print(f"Device       : {device}")
    print(f"Seeds        : {len(seeds)} ({seeds[0]}..{seeds[-1]})")
    print(f"n            : {args.n}")
    print(f"d_infer_steps: {args.d_infer_steps}", flush=True)

    ctx_b = build_model_b_ctx(args.pickle_b, "/root/ddpm_library_min", device)
    predictor = build_model_d(args.checkpoint_d, args.unconstrained_dir, ctx_b.land_np,
                              device, n_infer_steps=args.d_infer_steps)

    rows = []
    field_records = []
    t_start = time.time()
    for k, seed in enumerate(seeds):
        path_mask = biased_walk_path_fixed_coverage(
            ctx_b.land_np, n_unique=args.n_pixels, seed=seed, straight_bias=0.75)
        n_px = int(path_mask.sum())
        assert n_px == args.n_pixels

        t0 = time.time()
        rd = eval_seed_d(predictor, ctx_b, seed, path_mask, args.n, device)
        td = time.time() - t0

        rows.append(dict(seed=seed, r_dir_d=rd["r_dir"], r_mag_d=rd["r_mag"],
                         r_vec_d=rd["r_vec"], time_d_s=td))
        field_records.append(dict(seed=seed, ground_truth_d=rd["ground_truth"],
                                  predictions_d=rd["members"]))

        print(f"[{k + 1:3d}/{len(seeds)}] seed={seed:3d} px={n_px}  "
              f"D(100steps): r_dir={rd['r_dir']:+.3f} r_mag={rd['r_mag']:+.3f} "
              f"r_vec={rd['r_vec']:+.3f}  ({td:.1f}s)", flush=True)

    total_time = time.time() - t_start

    csv_path = os.path.join(args.out_dir, "d_100steps_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def agg(key):
        vals = [r[key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    md, sd = agg("r_dir_d"); mm, sm = agg("r_mag_d"); mv, sv = agg("r_vec_d")
    print(f"\nUnconstrainedStream @ {args.d_infer_steps} steps -- {len(seeds)} seeds, "
          f"{total_time / 60:.1f} min")
    print(f"  r_dir: mean={md:+.3f} std={sd:.3f}")
    print(f"  r_mag: mean={mm:+.3f} std={sm:.3f}")
    print(f"  r_vec: mean={mv:+.3f} std={sv:.3f}")

    fields_path = os.path.join(args.out_dir, "d_100steps_fields.pt")
    data = dict(
        seeds=torch.tensor([fr["seed"] for fr in field_records], dtype=torch.long),
        ground_truth_d=torch.from_numpy(np.stack([fr["ground_truth_d"] for fr in field_records])),
        predictions_d=torch.from_numpy(np.stack([fr["predictions_d"] for fr in field_records])),
    )
    torch.save(data, fields_path)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {fields_path}  ({os.path.getsize(fields_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
