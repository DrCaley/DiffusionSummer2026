"""
Coverage sweep plot: reconstruction error / predictive-uncertainty score vs how many
pixels the robot reveals. Reads each independent select_full run under
  Conditional DDPM/results/coverage_sweep/ps<STEPS>/selection_full.pt
(one per --path_steps) and plots CorrDiff (+ VCNN deterministic reference) against the
mean revealed-pixel fraction. Answers McCammon's planner question: "how much must the
robot measure to pin the field down?"

  python "Conditional DDPM/testing/coverage_plot.py"
"""
import argparse
import glob
import os
import re

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_OCEAN = 3787          # ocean cells in the 94x44 domain (for %->pixel conversion)


def load_point(pt):
    d = torch.load(pt, weights_only=False)
    rows = d["rows"]
    out = {}
    for cand in ("corrdiff", "vcnn"):
        cr = [r for r in rows if r["candidate"] == cand]
        if not cr:
            continue
        out[cand] = dict(
            cov=float(np.mean([r["cov_pct"] for r in cr])),
            rmse=float(np.nanmean([r["rmse_all_pct"] for r in cr])),
            energy=float(np.nanmean([r["energy_score"] for r in cr])),
            r_all=float(np.nanmean([r["r_overall"] for r in cr])),
            n=len(cr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep_dir", default="Conditional DDPM/results/coverage_sweep")
    ap.add_argument("--out", default="Conditional DDPM/results/coverage_sweep/coverage_sweep.png")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.sweep_dir, "ps*", "selection_full.pt")),
                   key=lambda p: int(re.search(r"ps(\d+)", p).group(1)))
    pts = [load_point(p) for p in files]
    pts = [p for p in pts if "corrdiff" in p]
    if not pts:
        print("no sweep .pt files found under", args.sweep_dir)
        return

    xs = [p["corrdiff"]["cov"] for p in pts]
    cd_rmse = [p["corrdiff"]["rmse"] for p in pts]
    cd_en = [p["corrdiff"]["energy"] for p in pts]
    has_vc = [i for i, p in enumerate(pts) if "vcnn" in p]
    vc_x = [pts[i]["vcnn"]["cov"] for i in has_vc]
    vc_rmse = [pts[i]["vcnn"]["rmse"] for i in has_vc]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), dpi=120)
    ax[0].plot(xs, cd_rmse, "o-", color="#8e44ad", label="CorrDiff")
    if vc_x:
        ax[0].plot(vc_x, vc_rmse, "s--", color="#7f8c8d", label="VCNN (deterministic)")
    ax[0].set_xlabel("% of ocean revealed (robot path)")
    ax[0].set_ylabel("RMSE %")
    ax[0].set_title("Reconstruction error vs coverage")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(xs, cd_en, "o-", color="#8e44ad", label="CorrDiff")
    ax[1].set_xlabel("% of ocean revealed (robot path)")
    ax[1].set_ylabel("energy score (vector CRPS)")
    ax[1].set_title("Predictive-uncertainty score vs coverage")
    ax[1].grid(alpha=.3)
    fig.suptitle("How much must the robot measure? Error & uncertainty vs revealed pixels",
                 y=1.02, fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")

    with open(os.path.join(args.sweep_dir, "coverage_sweep.md"), "w") as f:
        f.write("# Coverage sweep — CorrDiff (VCNN deterministic reference)\n\n"
                "Each row is an independent 100-frame select_full run at a different path "
                "length. `revealed %` = mean fraction of ocean cells the robot path "
                "observes; `~pixels` = that fraction of the 3787 ocean cells.\n\n"
                "| revealed % | ~pixels | CorrDiff RMSE% | CorrDiff energy | CorrDiff r_all | VCNN RMSE% |\n"
                "|---|---|---|---|---|---|\n")
        for p in pts:
            cd = p["corrdiff"]; vc = p.get("vcnn", {})
            f.write(f"| {cd['cov']:.1f} | {cd['cov']/100*N_OCEAN:.0f} | {cd['rmse']:.1f} "
                    f"| {cd['energy']:.3f} | {cd['r_all']:.2f} "
                    f"| {vc.get('rmse', float('nan')):.1f} |\n")

    print("wrote", args.out)
    for p in pts:
        cd = p["corrdiff"]
        print(f"  cov={cd['cov']:.1f}% (~{cd['cov']/100*N_OCEAN:.0f}px)  "
              f"corrdiff rmse={cd['rmse']:.1f} energy={cd['energy']:.3f} r_all={cd['r_all']:.2f}")


if __name__ == "__main__":
    main()
