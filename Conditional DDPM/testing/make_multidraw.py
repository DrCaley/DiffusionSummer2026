"""
Multi-draw figure: ground truth + individual posterior samples for one frame.

Shows how each sample compares to truth. The draws should AGREE near the robot path
(observations constrain them) and DIVERGE in the unobserved far field (many plausible
completions) — that divergence is the uncertainty. The ensemble MEAN is the best guess.

  python "Conditional DDPM/testing/make_multidraw.py" --frame 280 --candidate vcnn_centered
"""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.dirname(_here), os.path.join(_root, "Utils"),
           os.path.join(_root, "utils"), os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC
from conformal_calib import Pipeline
from make_paper_figure import quiver_panel, rmse_pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--hetero_ckpt",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--direct_ckpt", default="Models/direct/direct_last.pt")
    ap.add_argument("--corrdiff_steps", type=int, default=50)
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--candidate", default="hybrid",
                    choices=["coupled_ff", "vcnn_centered", "corrdiff", "hybrid"])
    ap.add_argument("--frame", type=int, default=280, help="split index")
    ap.add_argument("--n_draws", type=int, default=12)
    ap.add_argument("--n_show", type=int, default=6)
    ap.add_argument("--coupled_steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--inflate", type=float, default=1.0,
                    help="scale draw anomalies about the mean (e.g. 2.3 = conformal-calibrated)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="Conditional DDPM/results/figures/multidraw.png")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    pipe = Pipeline(args, device)
    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=2, lags=pipe.lags,
        data_mean=0.0, data_std=pipe.data_std, path_steps=args.path_steps,
        deterministic=True)
    ds.cond_ch = pipe.cond_ch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land

    draws, truth = pipe.gen(ds, args.frame, ocean, land, args.path_steps)
    b = IC.build_cond(ds, args.frame, args.path_steps, seed=args.frame)
    pm = b["path_mask"]
    pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
    src_f = int(ds.valid[args.frame])

    mean = np.mean(draws, axis=0)
    if args.inflate != 1.0:                              # show calibrated-scale spread
        draws = [((mean + args.inflate * (d - mean)) * ocean[None]).astype(np.float32)
                 for d in draws]
    vmax = float(np.percentile(np.sqrt((truth ** 2).sum(0))[ocean], 98))
    n = args.n_show
    print(f"device={device}  frame {src_f}  candidate={args.candidate}  showing {n} of "
          f"{len(draws)} draws  inflate={args.inflate}")

    fig, ax = plt.subplots(2, 4, figsize=(18, 8), dpi=120)
    quiver_panel(ax[0, 0], truth, land, "GROUND TRUTH", vmax, path=pm)
    quiver_panel(ax[0, 1], mean, land,
                 f"ensemble mean (best guess) — RMSE {rmse_pct(mean,truth,ocean):.0f}%",
                 vmax, path=pm)
    slots = [(0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]
    for i in range(min(n, len(slots))):
        d = draws[i]
        quiver_panel(ax[slots[i][0], slots[i][1]], d, land,
                     f"sample {i+1} — RMSE {rmse_pct(d,truth,ocean):.0f}%", vmax)
    for j in range(min(n, len(slots)), len(slots)):
        ax[slots[j][0], slots[j][1]].axis("off")

    fig.suptitle(f"Posterior samples vs ground truth — {args.candidate}, frame {src_f}, "
                 f"{100*(pm&ocean).sum()/ocean.sum():.1f}% coverage"
                 f"{'  (spread ×'+str(args.inflate)+', conformal-calibrated)' if args.inflate!=1 else ''}.  "
                 f"Samples agree near the red robot path (observed) and diverge in the "
                 f"unobserved regions — that divergence is the uncertainty.", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")
    print("  per-draw RMSE%: " + " ".join(f"{rmse_pct(d,truth,ocean):.0f}" for d in draws[:n]))


if __name__ == "__main__":
    main()
