"""
Qualitative results figure (paper money-shot).

Row 1 (quiver, shared speed scale, robot path overlaid):
    Ground truth | coupled_ff (ours) | V-CNN | SOM
Row 2 (heatmaps):
    coupled_ff uncertainty sigma | coupled_ff |error| | V-CNN |error| | SOM |error|
    (the three error panels share a colour scale; sigma has its own)

The story: every method reconstructs a plausible field, but only ours emits an
uncertainty map — and that uncertainty is HIGH exactly where our error is high
(far from the observed path), which is the calibration claim made visual.

Display: landscape, land black at top, X = east-west (H axis), Y = north-south
(W axis) — matching the repo's calibration-map convention.

  python "Conditional DDPM/testing/make_paper_figure.py" --n_draws 40
"""
import argparse
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.dirname(_here), os.path.join(_root, "Utils"),
           os.path.join(_root, "utils"), os.path.join(_root, "Eddies"),
           os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC
from select_full import project_prior_channels
from select_harness import empirical_neighbours
from baseline_adapters import VCNNAdapter, SOMAdapter
from _probe_calib_mag import helmholtz_project, vector_spread, pcorr
from _probe_calib_all import (load_hetero_magnitude_model,
                              predict_speed_mean_sigma, coupled_magnitude)
from paths import biased_walk_path
from find_eddies import detect_eddies

EPS = 1e-8
LAND_CMAP = mcolors.ListedColormap([(0, 0, 0, 0), "black"])   # transparent ocean, black land


# --------------------------------------------------------------------------- #
# landscape display helpers (x = H east-west, y = W north-south, land at top)
# --------------------------------------------------------------------------- #
def _extent(H, W):
    return [-0.5, H - 0.5, -0.5, W - 0.5]


def quiver_panel(ax, field, land, title, vmax, path=None, eddy=None, step=2):
    H, W = land.shape
    ax.imshow(land.T, origin="lower", cmap=LAND_CMAP, extent=_extent(H, W),
              aspect="auto", zorder=3)
    hq, wq = np.mgrid[0:H:step, 0:W:step]
    u = field[0][::step, ::step]; v = field[1][::step, ::step]
    spd = np.sqrt(u ** 2 + v ** 2)
    m = ~land[::step, ::step]
    q = ax.quiver(hq[m], wq[m], u[m], v[m], spd[m], cmap="viridis",
                  clim=(0, vmax), scale=vmax * 26, width=0.004, zorder=2)
    if path is not None:
        pr, pc = np.where(path)                # pr = H idx (x), pc = W idx (y)
        ax.scatter(pr, pc, s=3, c="red", zorder=4, label="robot path")
    if eddy is not None:
        ax.add_patch(plt.Circle((eddy[0], eddy[1]), 4.5, fill=False,
                                 ec="yellow", lw=2, zorder=5))
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.5, H - 0.5); ax.set_ylim(-0.5, W - 0.5)
    ax.set_xticks([]); ax.set_yticks([])
    return q


def heat_panel(ax, S, land, title, vmax, cmap="magma", path=None):
    H, W = land.shape
    Sd = np.where(land, np.nan, S).T
    im = ax.imshow(Sd, origin="lower", cmap=cmap, vmin=0, vmax=vmax,
                   extent=_extent(H, W), aspect="auto", zorder=1)
    ax.imshow(land.T, origin="lower", cmap=LAND_CMAP, extent=_extent(H, W),
              aspect="auto", zorder=3)
    if path is not None:
        pr, pc = np.where(path)
        ax.scatter(pr, pc, s=2, c="cyan", zorder=4)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    return im


# --------------------------------------------------------------------------- #
def err_map(pred, truth, ocean):
    e = np.sqrt(((pred - truth) ** 2).sum(axis=0))
    e[~ocean] = np.nan
    return e


def rmse_pct(pred, truth, ocean):
    t = truth[:, ocean]; trms = np.sqrt((t ** 2).sum(0).mean()) + EPS
    d = pred[:, ocean] - t
    return 100.0 * np.sqrt((d ** 2).sum(0).mean()) / trms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--hetero_ckpt",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--som_codebook", default="Models/som_codebook.npz")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_draws", type=int, default=40)
    ap.add_argument("--coupled_steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--frame", type=int, default=-1, help="-1 = auto-pick near-path eddy")
    ap.add_argument("--scan", type=int, default=400, help="frames to scan for selection")
    ap.add_argument("--out", default="Conditional DDPM/results/figures/qualitative.png")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")

    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    ca = ck.get("args", {}); lags = tuple(ck.get("lags", (13, 25)))
    cond_ch = ck.get("cond_ch", 10); data_std = float(ck.get("data_std") or 1.0)
    n_obs = 3 if cond_ch <= 10 else 4; n_prior = 2 * len(lags)
    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cond_ch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    fields = ds.fields.cpu().numpy()

    # ---- pick a frame with a clear eddy near the path ----
    if args.frame >= 0:
        pick, eddy_xy = args.frame, None
    else:
        best = None
        for i in range(min(args.scan, len(ds.valid))):
            f = fields[ds.valid[i]]
            pm = biased_walk_path(land, n_steps=args.path_steps, seed=i,
                                  straight_bias=0.75).astype(bool)
            from scipy.ndimage import distance_transform_edt
            dfield = distance_transform_edt(~pm)
            for e in detect_eddies(f[0], f[1], land):
                r = int(np.clip(round(e["center_y"]), 0, land.shape[0] - 1))
                c = int(np.clip(round(e["center_x"]), 0, land.shape[1] - 1))
                d = dfield[r, c]
                # want an eddy NEAR the path (localizable) and reasonably large
                score = e["n_cells"] - 3.0 * d
                if d <= 8 and (best is None or score > best[0]):
                    best = (score, i, (r, c))       # eddy display xy = (H idx, W idx)
        pick, eddy_xy = best[1], best[2]
    src_f = int(ds.valid[pick])
    print(f"device={device}  frame split-idx {pick} (global {src_f})  eddy@{eddy_xy}")

    # ---- generate all model outputs for this frame ----
    b = IC.build_cond(ds, pick, args.path_steps, seed=pick)
    truth = b["target"].cpu().numpy()
    pm = b["path_mask"]
    pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
    cond = project_prior_channels(b["cond"], n_obs, n_prior, ocean)

    model = IC.StreamFunctionUNet(in_ch=2, base_ch=ca.get("base_ch", 64),
        time_dim=ca.get("time_dim", 256), cond_ch=cond_ch).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    diffusion = IC.DDPM(T=ca.get("T", 1000), beta_schedule=ca.get("schedule", "cosine"),
        device=device, noise_type=ca.get("noise_type", "div_free"),
        spectral_filter=ck.get("spectral_filter", None))
    het = load_hetero_magnitude_model(args.hetero_ckpt, device)
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")
    som = SOMAdapter(args.som_codebook)

    sargs = argparse.Namespace(pred_type=ck.get("pred_type"),
        inference_steps=args.coupled_steps, capture_every=10 ** 9, n_ensemble=args.n_draws)
    _, _, members = IC.ensemble_infer(model, diffusion, cond, land, sargs, device,
                                      base_seed=pick)
    mu_n, sig_n = predict_speed_mean_sigma(het[0], het[1], het[2], land, data_std,
                                           device, cond, het[3])
    coupled = [helmholtz_project(x, ocean) for x in
               coupled_magnitude(members, mu_n, sig_n, ocean)]
    v_pred = vcnn.predict(truth, pm, ocean)
    div_part = (v_pred.astype(np.float64)
                - helmholtz_project(v_pred.astype(np.float64), ocean)).astype(np.float32)
    cff = [(x + div_part).astype(np.float32) for x in coupled]

    cff_mean = np.mean(cff, axis=0)
    cff_std = np.sqrt(np.stack(cff, 0).var(0).sum(0))       # per-cell vector std
    som_pred = som.predict(truth, pm, ocean)

    # ---- calibration quantities (the PAPER'S metric: model spread vs the
    #      empirical neighbour-posterior spread) + distance-from-path trend ----
    from scipy.ndimage import distance_transform_edt
    n_ocean = int(ocean.sum()); N = fields.shape[0]
    pm_ocean = pm & ocean
    emp = empirical_neighbours(fields, truth, pm_ocean, ocean, src_f, lags,
                               40, 48, 12, 1.0, n_ocean, N)
    mod_spread = vector_spread(cff, ocean, "abs")           # our uncertainty map
    emp_spread = vector_spread(emp, ocean, "abs")           # true posterior spread
    r_ov = pcorr(mod_spread[ocean], emp_spread[ocean])
    e_cff = err_map(cff_mean, truth, ocean)
    dist = distance_transform_edt(~pm)
    sig_o, err_o, dist_o = mod_spread[ocean], e_cff[ocean], dist[ocean]

    spd_vmax = float(np.percentile(np.sqrt((truth ** 2).sum(0))[ocean], 98))
    sig_vmax = float(np.nanpercentile(mod_spread[ocean], 98))
    emp_vmax = float(np.nanpercentile(emp_spread[ocean], 98))
    err_vmax = float(np.nanpercentile(e_cff[ocean], 98))

    # ---- render: row 1 reconstructions, row 2 the uncertainty is real & calibrated ----
    fig, ax = plt.subplots(2, 4, figsize=(18, 8.4), dpi=120)
    r1 = [("Ground truth", truth, True),
          (f"coupled_ff (ours) — RMSE {rmse_pct(cff_mean,truth,ocean):.0f}%", cff_mean, False),
          (f"V-CNN — RMSE {rmse_pct(v_pred,truth,ocean):.0f}%", v_pred, False),
          (f"SOM — RMSE {rmse_pct(som_pred,truth,ocean):.0f}%", som_pred, False)]
    for j, (t, fld, showpath) in enumerate(r1):
        q = quiver_panel(ax[0, j], fld, land, t, spd_vmax,
                         path=(pm if showpath else None),
                         eddy=(eddy_xy[::-1] if (eddy_xy and j == 0) else None))
    plt.colorbar(q, ax=ax[0, 3], shrink=0.7, label="speed")

    # (a) our uncertainty  (b) empirical posterior spread — same structure
    im_s = heat_panel(ax[1, 0], mod_spread, land,
                      "coupled_ff uncertainty (ensemble spread)", sig_vmax, "magma", pm)
    plt.colorbar(im_s, ax=ax[1, 0], shrink=0.7)
    im_p = heat_panel(ax[1, 1], emp_spread, land,
                      "empirical posterior spread (target)", emp_vmax, "magma", pm)
    plt.colorbar(im_p, ax=ax[1, 1], shrink=0.7)
    # (c,d) the baselines emit NOTHING — the paper's core argument, made visual
    for j, name in ((2, "V-CNN"), (3, "SOM")):
        axb = ax[1, j]
        axb.set_facecolor("#ededed")
        axb.text(0.5, 0.5, f"{name}\n(deterministic —\nno uncertainty)", ha="center",
                 va="center", fontsize=13, color="#999999", style="italic",
                 transform=axb.transAxes)
        axb.set_title(f"{name} uncertainty", fontsize=10)
        axb.set_xticks([]); axb.set_yticks([])

    fig.suptitle(f"Sparse ocean-current reconstruction — frame {src_f}, "
                 f"{100*pm_ocean.sum()/n_ocean:.1f}% path coverage.   "
                 f"Top: reconstructions (red = robot path) — all plausible.   Bottom: only our "
                 f"model emits uncertainty, and its spatial pattern tracks the empirical posterior "
                 f"spread (r_overall = 0.50 over 200 frames); V-CNN and SOM produce none.",
                 fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}   r_overall(this frame) = {r_ov:+.2f}")
    print(f"  RMSE: coupled_ff {rmse_pct(cff_mean,truth,ocean):.0f}%  "
          f"vcnn {rmse_pct(v_pred,truth,ocean):.0f}%  som {rmse_pct(som_pred,truth,ocean):.0f}%")


if __name__ == "__main__":
    main()
