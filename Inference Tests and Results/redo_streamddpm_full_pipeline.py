"""
redo_streamddpm_full_pipeline.py
===================================
Recomputes ONLY the StreamDDPM (Model B) side of the 3-methods uncertainty
run, this time using the FULL fused pipeline (direction/stream-function
ensemble + heteroscedastic magnitude UNet, coupled via fuse_coupled +
Helmholtz reprojection) instead of the bare direction model. MCG-linear and
DPS-linear are untouched.

Same 50 seeds, same empirical-neighbour search, same 3 correlation metrics.
Writes its own small output (b_full_results.csv / b_full_fields.pt); a
separate merge step splices these into the existing 3-methods results.csv /
summary.txt / fields.pt, replacing only the B columns/tensors.

Usage (from /root/Repaint_vs_DPS/):
    python redo_streamddpm_full_pipeline.py \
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

SEEDS = list(range(0, 700, 7))
NEW_SEEDS = SEEDS[50:100]  # 350..693, same block as the 3-methods run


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


def build_model_b(pickle_b, ddpm_root, device, path_steps):
    sys.path.insert(0, os.path.join(ddpm_root, "src"))
    sys.path.insert(0, os.path.join(ddpm_root, "scripts"))
    from stream_eval_lib import StreamEvalContext

    ctx = StreamEvalContext(pickle_path=pickle_b, device=device, path_steps=path_steps)
    print(f"[Model B] StreamDDPM FULL pipeline (direction + hetero magnitude fuse)  "
          f"pred_type={ctx.pred_type}  cond_ch={ctx.cond_ch}  T={ctx.diffusion.T}  "
          f"lags={ctx.lags}  n_test={len(ctx.valid)}  data_std={ctx.data_std:.5f}", flush=True)
    return ctx


def eval_seed_b_full(ctx, seed, n, device):
    from ddpm_library.stream import ensemble_infer, fuse_coupled

    src_idx = seed % len(ctx.valid)
    cond, target, path_mask, cov, f = ctx.frame_conditioning(src_idx, seed=seed)
    empirical = ctx.empirical_neighbours(src_idx, path_mask, n_emp=n,
                                         guard=48, min_sep=12, prior_weight=1.0)
    cond_t = cond if torch.is_tensor(cond) else torch.from_numpy(cond).float()

    members = ensemble_infer(ctx.model, ctx.diffusion, cond_t, ctx.land_np,
                             n_members=n, inference_steps=100, device=device,
                             base_seed=seed, pred_type=ctx.pred_type)

    fused = fuse_coupled(members, cond_t, ctx.land_np,
                         ctx.het_net, ctx.hsm, ctx.hss, ctx.het_clip,
                         ctx.data_std, device)

    r_dir, r_mag, r_vec = three_correlations(empirical, fused, ctx.ocean_np)
    target_np = target if isinstance(target, np.ndarray) else target.cpu().numpy()

    return dict(
        r_dir=r_dir, r_mag=r_mag, r_vec=r_vec, cov=cov,
        ground_truth=target_np.astype(np.float32),
        path_mask=np.asarray(path_mask, dtype=bool),
        members=np.stack(fused, axis=0).astype(np.float32),
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle_b", required=True)
    p.add_argument("--ddpm_root", required=True)
    p.add_argument("--n_seeds", type=int, default=50)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--path_steps", type=int, default=90)
    p.add_argument("--out_dir", required=True,
                   help="Same out_dir as the 3-methods run; writes b_full_results.csv "
                        "and b_full_fields.pt alongside the existing files (does not "
                        "overwrite results.csv/fields.pt -- that's the separate merge step).")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    seeds = NEW_SEEDS[:args.n_seeds]

    print(f"Device   : {device}")
    print(f"Seeds    : {len(seeds)} ({seeds[0]}..{seeds[-1]})")
    print(f"n        : {args.n}", flush=True)

    ctx_b = build_model_b(args.pickle_b, args.ddpm_root, device, args.path_steps)

    rows = []
    field_records = []
    t_start = time.time()

    for k, seed in enumerate(seeds):
        t0 = time.time()
        rb = eval_seed_b_full(ctx_b, seed, args.n, device)
        tb = time.time() - t0

        rows.append(dict(seed=seed, r_dir_b=rb["r_dir"], r_mag_b=rb["r_mag"],
                         r_vec_b=rb["r_vec"], cov_b=rb["cov"], time_b_s=tb))
        field_records.append(dict(seed=seed, ground_truth_b=rb["ground_truth"],
                                  path_mask_b=rb["path_mask"], predictions_b=rb["members"]))

        print(f"[{k + 1:3d}/{len(seeds)}] seed={seed:3d}  "
              f"B(full): r_dir={rb['r_dir']:+.3f} r_mag={rb['r_mag']:+.3f} "
              f"r_vec={rb['r_vec']:+.3f}  ({tb:.1f}s)", flush=True)

    total_time = time.time() - t_start

    csv_path = os.path.join(args.out_dir, "b_full_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def agg(key):
        vals = [r[key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    md, sd = agg("r_dir_b"); mm, sm = agg("r_mag_b"); mv, sv = agg("r_vec_b")
    print(f"\nStreamDDPM FULL pipeline -- {len(seeds)} seeds, {total_time/60:.1f} min")
    print(f"  r_dir: mean={md:+.3f} std={sd:.3f}")
    print(f"  r_mag: mean={mm:+.3f} std={sm:.3f}")
    print(f"  r_vec: mean={mv:+.3f} std={sv:.3f}")

    fields_path = os.path.join(args.out_dir, "b_full_fields.pt")
    data = dict(
        seeds=torch.tensor([fr["seed"] for fr in field_records], dtype=torch.long),
        ground_truth_b=torch.from_numpy(np.stack([fr["ground_truth_b"] for fr in field_records])),
        path_mask_b=torch.from_numpy(np.stack([fr["path_mask_b"] for fr in field_records])),
        predictions_b=torch.from_numpy(np.stack([fr["predictions_b"] for fr in field_records])),
    )
    torch.save(data, fields_path)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {fields_path}  ({os.path.getsize(fields_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
