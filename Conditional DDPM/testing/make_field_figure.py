"""
Meeting/paper figure: one frame, three panels —
  (1) true current field, (2) CorrDiff ensemble-mean reconstruction, (3) calibrated
  uncertainty map (q * ensemble spread, m/s) — AUV path overlaid on all panels.

Panels 1-2 share one speed colorbar; arrows show direction. Panel 3 is the per-cell
90% half-width in m/s. Frame chosen as the most dynamic of --scan candidates (highest
mean speed), or set --idx explicitly.

  /venv/main/bin/python "Conditional DDPM/testing/make_field_figure.py" --scan 24
"""
import argparse
import os
import sys

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.dirname(_here), os.path.join(_root, "Utils"),
           os.path.join(_root, "utils"), os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC
from baseline_adapters import VCNNAdapter
from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_corrdiff_v2 import dist_channel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--idx", type=int, default=-1, help="frame index; -1 = pick most dynamic")
    ap.add_argument("--scan", type=int, default=24, help="candidates scanned when --idx -1")
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--conformal_q", type=float, default=1.9, help="calibration scale for the spread")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="Conditional DDPM/results/field_figure.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    lags = tuple(ck.get("lags", (13, 25))); data_std = float(ck.get("data_std") or 1.0)
    diff = VDiffusion(T=1000, device=device)
    d = torch.load(args.corr_ckpt, map_location=device, weights_only=False)
    a = d.get("args", {})
    net = UNet(in_ch=2 + d["total_cond"], base_ch=a.get("base_ch", 64),
               time_dim=a.get("time_dim", 256), out_ch=2).to(device)
    net.load_state_dict(d.get("ema", d["model"])); net.eval()
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")

    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = d["cond_ch"]
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    ocean_t = torch.from_numpy(ocean)

    if args.idx >= 0:
        idx = args.idx
    else:                                   # most dynamic frame among scanned candidates
        rng = np.random.default_rng(args.seed)
        cand = sorted(int(x) for x in rng.choice(len(ds.valid), size=args.scan, replace=False))
        speeds = [float(np.sqrt((ds.fields[int(ds.valid[i])].numpy() ** 2).sum(0))[ocean].mean())
                  for i in cand]
        idx = cand[int(np.argmax(speeds))]
    b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
    true = b["target"].cpu().numpy()
    pm = b["path_mask"]; pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
    v_pred = vcnn.predict(true, pm, ocean)
    cond = torch.cat([b["cond"], torch.from_numpy(v_pred),
                      torch.from_numpy(dist_channel(pm)[None])], 0).unsqueeze(0)
    r = ddim_sample_residual(net, cond, ocean_t, diff, device, args.n_draws, args.steps, seed=idx)
    draws = np.stack([(v_pred + rr.cpu().numpy()) * ocean[None] for rr in r], 0)
    mu = draws.mean(0); sd = draws.std(0)
    unc = args.conformal_q * np.sqrt((sd ** 2).sum(0)) * data_std       # 90% half-width, m/s
    spd_t = np.sqrt((true ** 2).sum(0)) * data_std
    spd_m = np.sqrt((mu ** 2).sum(0)) * data_std

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H, W = ocean.shape
    yy, xx = np.mgrid[0:H, 0:W]
    st = 4                                                              # arrow stride
    vmax = max(spd_t[ocean].max(), spd_m[ocean].max())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2))
    py, px = np.where(pm)
    for ax, spd, uv, title in ((axes[0], spd_t, true, "True field"),
                               (axes[1], spd_m, mu, "CorrDiff reconstruction")):
        img = np.where(ocean, spd, np.nan)
        ax.imshow(img, cmap="viridis", vmin=0, vmax=vmax)
        m = ocean & ((yy % st == 0) & (xx % st == 0))
        ax.quiver(xx[m], yy[m], uv[0][m], -uv[1][m], color="w", scale=25, width=0.003, alpha=0.85)
        ax.scatter(px, py, s=4, c="red", marker="o", linewidths=0)
        ax.set_title(title, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
    im0 = axes[1].images[0]
    unc_img = np.where(ocean, unc, np.nan)
    im2 = axes[2].imshow(unc_img, cmap="magma")
    axes[2].scatter(px, py, s=4, c="cyan", marker="o", linewidths=0)
    axes[2].set_title("Calibrated uncertainty (90% half-width)", fontsize=13)
    axes[2].set_xticks([]); axes[2].set_yticks([])
    fig.colorbar(im0, ax=axes[:2], shrink=0.85, label="speed (m/s)")
    fig.colorbar(im2, ax=axes[2], shrink=0.85, label="m/s")
    fig.suptitle(f"Reconstruction from {int(pm.sum())} observations along an AUV path "
                 f"(red) — frame {idx}", fontsize=13)
    out = os.path.join(_root, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}  (frame {idx}, mean speed {spd_t[ocean].mean():.3f} m/s)")
    print("FIELD_FIGURE_DONE")


if __name__ == "__main__":
    main()
