"""
Eddy-metric audit — PART A: truth-eddy census (no model, fast).

The 200-frame comparison reported near-zero eddy hit-rates for EVERY method. Before
concluding "nobody finds eddies," we must know whether that is a genuine information
limit (truth eddies sit in the UNOBSERVED far field, so no reconstruction can place
them) or an artifact of a too-strict metric. This script answers that with ground
truth alone:

  * how many eddies exist per frame, at Okubo-Weiss thresholds 1.5 / 2.0 / 2.5
  * for each truth eddy, its distance to the robot path (same biased walk the model
    conditions on) -> near-path vs far-field split
  * how many are even reachable-by-observation (within a few cells of the path)

If most truth eddies are far from the path, near-zero recall is EXPECTED and correct;
the honest paper statement becomes "eddy localization is information-limited to the
observed corridor," and the metric should be reported near-path only (or dropped).

  python Eddies/eddy_audit.py --n_frames 1680 --path_steps 90
"""
import argparse
import os
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, ".."))
for _p in (_here, os.path.join(_root, "Utils"), os.path.join(_root, "utils"),
           os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from cond_dataset import ConditionalOceanDataset
from find_eddies import detect_eddies
from paths import biased_walk_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=1680)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--straight_bias", type=float, default=0.75)
    ap.add_argument("--min_cells", type=int, default=16)
    ap.add_argument("--circ", type=float, default=0.55)
    args = ap.parse_args()

    ds = ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=(13, 25),
        data_mean=0.0, data_std=1.0, path_steps=args.path_steps, deterministic=True)
    land_np = ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land_np
    fields = ds.fields.cpu().numpy()
    n = min(args.n_frames, len(ds.valid))
    # eddy detection is Okubo-Weiss-threshold based => scale-invariant, so raw units OK

    OW = [1.5, 2.0, 2.5]
    NEAR = [3, 5, 8]                       # "eddy core within k cells of the path"
    counts = {ow: 0 for ow in OW}
    frames_with = {ow: 0 for ow in OW}
    dists = []                            # distance to path for every ow=2.0 eddy
    near_ct = {k: 0 for k in NEAR}
    cov_sum = 0.0

    for i in range(n):
        f = fields[ds.valid[i]]                       # (2, H, W)
        pm = biased_walk_path(land_np, n_steps=args.path_steps, seed=i,
                              straight_bias=args.straight_bias).astype(bool)
        cov_sum += 100.0 * (pm & ocean_np).sum() / ocean_np.sum()
        dfield = distance_transform_edt(~pm)          # (H, W) dist to nearest path cell
        for ow in OW:
            eds = detect_eddies(f[0], f[1], land_np, ow_threshold=ow,
                                min_cells=args.min_cells, circ_threshold=args.circ)
            counts[ow] += len(eds)
            frames_with[ow] += 1 if eds else 0
            if ow == 2.0:
                for e in eds:
                    # eddy (H,W) index: row = center_y (0..H), col = center_x (0..W)
                    r = int(np.clip(round(e["center_y"]), 0, land_np.shape[0] - 1))
                    c = int(np.clip(round(e["center_x"]), 0, land_np.shape[1] - 1))
                    d = float(dfield[r, c])
                    dists.append(d)
                    for k in NEAR:
                        near_ct[k] += 1 if d <= k else 0
        if (i + 1) % 250 == 0:
            print(f"  {i+1}/{n}", flush=True)

    dists = np.array(dists)
    print(f"\n=== TRUTH-EDDY CENSUS ({n} {['train','val','test'][args.split]} frames, "
          f"mean path coverage {cov_sum/n:.1f}%) ===")
    print(f"{'OW thr':>7} {'eddies':>8} {'per-frame':>10} {'frames w/ >=1':>14}")
    for ow in OW:
        print(f"{ow:>7} {counts[ow]:>8} {counts[ow]/n:>10.3f} "
              f"{100*frames_with[ow]/n:>12.1f}%")
    print(f"\n  Distance of truth eddies (OW=2.0) to the robot path:")
    if len(dists):
        for p in (10, 25, 50, 75, 90):
            print(f"    {p}th pct distance = {np.percentile(dists, p):.1f} cells")
        print(f"    mean = {dists.mean():.1f}  max = {dists.max():.1f} cells")
        tot = len(dists)
        print(f"\n  Reachable fraction (eddy core within k cells of the path):")
        for k in NEAR:
            print(f"    <= {k} cells: {near_ct[k]}/{tot} = {100*near_ct[k]/tot:.1f}%")
        print(f"\n  INTERPRETATION: {100*near_ct[5]/tot:.0f}% of truth eddies are within "
              f"5 cells of the path (potentially localizable); "
              f"{100*(tot-near_ct[5])/tot:.0f}% are in the unobserved far field.")


if __name__ == "__main__":
    main()
