"""
Canonical probabilistic-skill evaluation — the two headline metrics, standardized so the
same harness scales to a full multi-method winner comparison.

  (1) CRPS / energy score (physical m/s) — the single proper score. A deterministic method
      is scored as a 1-member ensemble, for which CRPS reduces exactly to MAE, giving a fair
      deterministic-vs-probabilistic yardstick (VCNN's CRPS == its MAE).
  (2) Reliability diagram — empirical coverage vs nominal level, the calibration certificate,
      summarized per method by ECE = mean_level |empirical − nominal|. Saved as a PNG.
      (Deterministic methods have no intervals and are omitted from the diagram.)

Adding a method for the full comparison is a one-line entry in build_methods(): return the
method's ensemble (a list of (2,H,W) fields) for the current frame. Classical baselines
(coupled stream-fn / GP / SOM) plug in the same way via their adapters — see EXTENSION note.

  /venv/main/bin/python "Conditional DDPM/testing/crps_reliability.py" --n_frames 120
"""
import argparse
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")          # sklearn GP ConvergenceWarning spam

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.dirname(_here), os.path.join(_root, "Utils"),
           os.path.join(_root, "utils"), os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC
import selection_metrics as SM
import structural_metrics as STM
import spectral_metrics as SPM
from scipy import ndimage
from scipy.spatial.distance import cdist
from select_harness import accuracy_metrics, near_far_masks, eddy_score, _HAVE_EDDIES
if _HAVE_EDDIES:
    from find_eddies import detect_eddies
from baseline_adapters import VCNNAdapter, GPAdapter, SOMAdapter
from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_corrdiff_v2 import dist_channel
from select_full import project_prior_channels
from _probe_calib_all import (load_hetero_magnitude_model, predict_speed_mean_sigma,
                              coupled_magnitude)
from _probe_calib_mag import helmholtz_project

# Nominal levels for the reliability diagram (fine grid → smooth curve).
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

# Displacement-tolerant structural metrics (see score_structural).
STRUCT_KEYS = ("ke_ratio", "ke_ratio_small", "spec_logerr",           # RAPSD (canonical)
               "fss_skilful", "fss_9",                                # neighborhood family
               "eddy_hit", "eddyProb", "eddyRec_any", "eddyRec_maj",   # ocean-native objects
               "eddyRec_any_near", "eddyRec_any_far",
               "sal_S", "sal_S_drw", "sal_A", "sal_A_drw", "sal_L",    # SAL (S/A headline-able)
               "ssim", "acc_cc", "emd", "mode_iou", "vec_corr")        # supplementary


# ----------------------------------------------------------------------------- loaders
def load_resid(ckpt, device):
    """VCNN-anchored residual model (corrdiff / noise5 / v3 / sigma-dial). Returns
    (net, use_dist, cond_ch, sig_cfg) where sig_cfg = (noise_cond?, noise_max)."""
    d = torch.load(ckpt, map_location=device, weights_only=False)
    assert d.get("mean_type", "vcnn") == "vcnn", f"{ckpt}: expected mean_type=vcnn"
    a = d.get("args", {})
    net = UNet(in_ch=2 + d["total_cond"], base_ch=a.get("base_ch", 64),
               time_dim=a.get("time_dim", 256), out_ch=2).to(device)
    net.load_state_dict(d.get("ema", d["model"])); net.eval()
    return net, d.get("use_dist", False), d["cond_ch"], \
        (bool(d.get("noise_cond", False)), float(d.get("noise_max", 0.0)))


def load_direct(ckpt, device):
    """Anchor-free direct model (x0 = truth, cond concat only)."""
    d = torch.load(ckpt, map_location=device, weights_only=False)
    assert d.get("kind") == "direct", f"{ckpt}: expected kind=direct"
    a = d.get("args", {})
    net = UNet(in_ch=2 + d["cond_ch"], base_ch=a.get("base_ch", 64),
               time_dim=a.get("time_dim", 256), out_ch=2).to(device)
    net.load_state_dict(d.get("ema", d["model"])); net.eval()
    return net, d["cond_ch"]


# ----------------------------------------------------------------------------- scoring
def score_ensemble(members, true, ocean, data_std, near, far):
    """CRPS/energy in physical m/s (linear in units → scale by data_std) + coverage curve
    + angle error (deg) + near-path per-draw RMSE% (observation consistency) + the two
    community-standard calibration diagnostics: spread-skill ratio and rank histogram
    (GenCast-aligned). SSR/rank need >1 member → NaN for deterministic methods."""
    c = SM.crps(members, true, ocean)
    cov = SM.interval_coverage(members, true, ocean, LEVELS)["uv"]
    am = accuracy_metrics(members, true, ocean, near, far, data_std)
    if len(members) > 1:
        ssr = SM.spread_skill(members, true, ocean)["spread_skill_ratio"]
        rh = SM.rank_histogram(members, true, ocean)
        rri, rout = rh["rank_ri"], rh["rank_outlier"]
    else:
        ssr = rri = rout = float("nan")
    cf = SM.crps_fair(members, true, ocean)
    cp = SM.crps_pooled(members, true, ocean, scales=(1, 4, 8))
    mu = np.mean(members, axis=0)                       # RMSE split obs / unobserved
    obs_m = near & ocean; un_m = (~near) & ocean
    rm = lambda m: (float(np.sqrt(((mu - true) ** 2)[:, m].mean())) * data_std
                    if m.any() else float("nan"))       # noqa: E731
    return dict(crps=c["crps_uv"] * data_std, energy=c["energy_score"] * data_std,
                crps_fair=cf["crps_fair_uv"] * data_std,
                crps_pool4=cp["crps_pool_4"] * data_std, crps_pool8=cp["crps_pool_8"] * data_std,
                rmse_ms=float(np.sqrt(am["mse_m2"])), angle=am["angle_all_deg"],
                rmse_obs=rm(obs_m), rmse_unobs=rm(un_m),
                near=am["rmse_near_pct"], ssr=ssr, rank_ri=rri, rank_out=rout,
                cov={p: cov[p] for p in LEVELS})


def ensemble_eddy_recall(members, true, land, pm, match_dist=5.0, near_cells=10.0):
    """Object-level use of the ENSEMBLE (not just its mean): for each truth eddy, the
    fraction of draws containing a matching core (same polarity, within match_dist cells,
    Okubo-Weiss detection). Returns
      eddyProb          mean matched fraction over truth eddies — the probability the
                        ensemble assigns to real eddies
      eddyRec_any       recall counting eddies matched in >=1 draw (ensemble chance recall)
      eddyRec_maj       recall at >=50% of draws (confident recall)
      eddyRec_any_near/far   any-draw recall split by eddy-center distance to the
                        observation path (<= / > near_cells) — far-field eddies are
                        genuinely data-unconstrained; the split keeps that honest.
    NaN where a frame has no truth eddies (or none in a distance class)."""
    nanres = dict(eddyProb=float("nan"), eddyRec_any=float("nan"), eddyRec_maj=float("nan"),
                  eddyRec_any_near=float("nan"), eddyRec_any_far=float("nan"))
    if not _HAVE_EDDIES:
        return nanres
    te = detect_eddies(true[0], true[1], land)
    if not te:
        return nanres
    draws_e = [detect_eddies(m[0], m[1], land) for m in members]
    frac = np.array([np.mean([any(p["type"] == t["type"] and
                                  np.hypot(p["center_x"] - t["center_x"],
                                           p["center_y"] - t["center_y"]) <= match_dist
                                  for p in pe) for pe in draws_e]) for t in te])
    dist_path = ndimage.distance_transform_edt(~pm)
    H, W = dist_path.shape                              # centers: center_y=row(H), center_x=col(W)
    d_e = np.array([dist_path[min(max(int(round(t["center_y"])), 0), H - 1),
                              min(max(int(round(t["center_x"])), 0), W - 1)] for t in te])
    near = d_e <= near_cells
    rec = lambda f: float(np.mean(f > 0)) if f.size else float("nan")   # noqa: E731
    return dict(eddyProb=float(frac.mean()), eddyRec_any=rec(frac),
                eddyRec_maj=float(np.mean(frac >= 0.5)),
                eddyRec_any_near=rec(frac[near]), eddyRec_any_far=rec(frac[~near]))


def weighted_reference_maps(fields, true, pm_ocean, ocean, src_f, lags, sigma,
                            guard=48, ess_floor=50.0, loc_radius=15.0, tile=8):
    """The professor's evaluation reference: the EMPIRICAL POSTERIOR over the historical
    catalog given the noisy observations. Likelihood weights over ALL catalog fields,
        w_i ∝ exp(−‖y − x_i[obs]‖² / 2σ²),
    with σ = the sensor-noise level — the σ-dial pins the kernel bandwidth, so it is not a
    free parameter (σ→0 recovers the old k-NN construction). Two anti-collapse builds
    (Snyder et al. 2008: naive weighting degenerates with ~180 obs dims):
      global : adaptive tempering — exponent × 1/T, T doubled until ESS ≥ ess_floor
               (fractional likelihood; preserves field ranking, flattens honestly)
      local  : per-tile weights from only the observations within loc_radius of the tile
               centre (localization — few local obs ⇒ healthy ESS; matches the physics of
               finite correlation lengths, and is the natural build for a SPREAD MAP)
    Returns ref spread maps (vector std, (H,W)) for both builds + the honesty diagnostics
    (raw ESS at T=1, the T used, min local ESS). Catalog excludes ±guard around src_f and
    its lag frames — same protocol as the analog machinery."""
    N = fields.shape[0]
    valid = np.ones(N, bool)
    for c in [src_f] + [src_f - l for l in lags] + [src_f + l for l in lags]:
        valid[max(0, c - guard):min(N, c + guard + 1)] = False
    cat = fields[valid].astype(np.float32)                 # (M,2,H,W)
    obs = true[:, pm_ocean]                                # (2,n_obs)
    R2 = (cat[:, :, pm_ocean] - obs[None]) ** 2            # (M,2,n_obs)
    per_obs_r2 = R2.sum(1)                                 # (M,n_obs) u+v residual² per obs
    d2 = per_obs_r2.sum(1)                                 # (M,)

    def _norm_w(expo):
        w = np.exp(expo - expo.max()); return w / w.sum()

    def _tempered(d2v, floor):
        T, w = 1.0, _norm_w(-d2v / (2 * sigma ** 2))
        while 1.0 / np.sum(w ** 2) < floor and T < 1e7:
            T *= 2.0
            w = _norm_w(-d2v / (2 * sigma ** 2 * T))
        return w, T

    def _wstd(w, x):                                       # weighted vector std, (H,W)
        mu = np.tensordot(w, x, axes=1)
        var = np.tensordot(w, x * x, axes=1) - mu * mu
        return np.sqrt(np.clip(var, 0, None).sum(0))

    w_raw = _norm_w(-d2 / (2 * sigma ** 2))
    ess_raw = float(1.0 / np.sum(w_raw ** 2))
    w_g, T_used = _tempered(d2, ess_floor)
    ref_std_global = _wstd(w_g, cat).astype(np.float32)

    H, W = ocean.shape
    obs_xy = np.argwhere(pm_ocean)
    ref_std_local = np.zeros((H, W), np.float32)
    ess_loc = []
    M = cat.shape[0]
    for ty in range(0, H, tile):
        for tx in range(0, W, tile):
            cy, cx = ty + tile / 2.0, tx + tile / 2.0
            sel = np.hypot(obs_xy[:, 0] - cy, obs_xy[:, 1] - cx) <= loc_radius
            if sel.any():
                wt, _ = _tempered(per_obs_r2[:, sel].sum(1), min(ess_floor, 20.0))
            else:                                          # no local data → climatological spread
                wt = np.full(M, 1.0 / M, np.float32)
            ess_loc.append(float(1.0 / np.sum(wt ** 2)))
            sl0, sl1 = slice(ty, min(ty + tile, H)), slice(tx, min(tx + tile, W))
            ref_std_local[sl0, sl1] = _wstd(wt, cat[:, :, sl0, sl1])
    return dict(ref_std_global=ref_std_global, ref_std_local=ref_std_local,
                ess_raw=ess_raw, temper_T=T_used, ess_local_min=float(np.min(ess_loc)))


def score_structural(members, true, ocean, land, pm, sal_d, clim):
    """Displacement-tolerant STRUCTURAL block. Mean-field metrics (the reported product):
    SAL on |vorticity| objects (Wernli 2008 — S>0 = too blurry, L = eddy displacement),
    Okubo-Weiss eddy hit-rate, MODE core displacement/IoU, EMD, vector correlation.
    Per-draw SAL S/A/L averages — realistic draws should keep S≈0 (and a less-damped A)
    where the ensemble mean necessarily blurs (perception–distortion, in SAL terms).
    Plus ensemble-level eddy recall (see ensemble_eddy_recall)."""
    mean = np.mean(members, axis=0)
    sal = STM.sal_score(mean[0], mean[1], true[0], true[1], ocean, d=sal_d)
    ed = eddy_score(mean, true, land)
    md = STM.mode_score(mean[0], mean[1], true[0], true[1], ocean)
    sp = SPM.spectrum_metrics(mean, true, ocean)        # RAPSD: the canonical structural check
    fs = SPM.fss(mean, true, ocean)                      # neighborhood family + skilful scale
    out = dict(sal_S=sal["S"], sal_A=sal["A"], sal_L=sal["L"],
               eddy_hit=ed["eddy_hit_rate"], mode_iou=md["iou"],
               ke_ratio=sp["ke_ratio"], ke_ratio_small=sp["ke_ratio_small"],
               spec_logerr=sp["spec_logerr"],
               fss_skilful=fs["fss_skilful_scale"], fss_9=fs["fss_9"],
               ssim=SPM.ssim_speed(mean, true, ocean),
               acc_cc=SPM.anomaly_cc(mean, true, clim, ocean),
               emd=STM.emd_distance(mean[0], mean[1], true[0], true[1], ocean),
               vec_corr=STM.vector_correlation(mean[0], mean[1], true[0], true[1], ocean))
    if len(members) > 1:
        ss = [STM.sal_score(m[0], m[1], true[0], true[1], ocean, d=sal_d) for m in members]
        out["sal_S_drw"] = float(np.nanmean([s["S"] for s in ss]))
        out["sal_A_drw"] = float(np.nanmean([s["A"] for s in ss]))
        out["sal_L_drw"] = float(np.nanmean([s["L"] for s in ss]))
    else:                                                # deterministic: draw == mean
        out["sal_S_drw"] = out["sal_S"]; out["sal_A_drw"] = out["sal_A"]
        out["sal_L_drw"] = out["sal_L"]
    out.update(ensemble_eddy_recall(members, true, land, pm))
    return out


def err_sd(members, true, ocean):
    """Per-component |error| and ensemble std over ocean cells — inputs to split conformal."""
    A = np.stack(members, 0)
    mu = A.mean(0); sd = A.std(0)
    ae = np.abs(true - mu)
    return (ae[:, ocean].ravel().astype(np.float32), sd[:, ocean].ravel().astype(np.float32))


def conformal_analysis(acc, data_std, levels):
    """Split conformal per method (2-fold cross-fit by frame parity). For each nominal level
    p, q_p = p-quantile of s=|y-mu|/sigma on the calibration fold; post-conformal coverage on
    the test fold = mean(s <= q_p). Returns the calibrated reliability curve, ECE, and the
    90% interval width (m/s) — the sharpness at matched calibration (the real discriminator)."""
    n = len(acc)
    postcov = {p: [] for p in levels}; widths = []
    for tp in (0, 1):
        cal = [acc[i] for i in range(n) if i % 2 != tp]
        tst = [acc[i] for i in range(n) if i % 2 == tp]
        if not cal or not tst:
            continue
        s_c = np.concatenate([a for a, _ in cal]) / (np.concatenate([s for _, s in cal]) + 1e-8)
        ae_t = np.concatenate([a for a, _ in tst]); sd_t = np.concatenate([s for _, s in tst])
        s_t = ae_t / (sd_t + 1e-8)
        for p in levels:
            postcov[p].append(float(np.mean(s_t <= float(np.quantile(s_c, p)))))
        widths.append(float(np.mean(2 * float(np.quantile(s_c, 0.9)) * sd_t) * data_std))
    curve = {p: float(np.mean(postcov[p])) for p in levels}
    return dict(curve=curve, cov90=curve[0.9],
                ece=float(np.mean([abs(curve[p] - p) for p in levels])),
                width90=float(np.mean(widths)))


def kernel_analog_ensemble(fields, true, pm_ocean, ocean, src_f, lags, m, guard, rng):
    """Idea 1 (professor): the classical baseline. Weight EVERY historical field by a Gaussian
    kernel on observed-pixel similarity (self-tuning bandwidth = per-frame median distance),
    with temporal guards against near-copies, then draw m fields ∝ weights. This is the
    kernel-weighted analog ensemble / Analog Data Assimilation predictor the model must beat."""
    N = fields.shape[0]
    obs = true[:, pm_ocean]                                  # (2, n_known)
    d2 = ((fields[:, :, pm_ocean] - obs[None]) ** 2).sum(axis=(1, 2))   # (N,) obs distance
    valid = np.ones(N, bool)
    for c in [src_f] + [src_f - l for l in lags] + [src_f + l for l in lags]:
        valid[max(0, c - guard):min(N, c + guard + 1)] = False
    idx = np.where(valid)[0]
    d2v = d2[idx]
    w = np.exp(-d2v / (np.median(d2v) + 1e-12)); w /= w.sum()
    pick = rng.choice(idx, size=m, replace=True, p=w)
    return [(fields[i] * ocean[None]).astype(np.float32) for i in pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--noise5_ckpt", default="Models/corrdiff_noise5/corrdiff_v2_last.pt")
    ap.add_argument("--v3_ckpt", default="Models/corrdiff_v3/corrdiff_v3_last.pt")
    ap.add_argument("--sigma_ckpt", default="Models/corrdiff_sigma/corrdiff_v2_last.pt")
    ap.add_argument("--sigma_eval", type=float, default=0.05,
                    help="sensor-noise level fed to the sigma-dial model at inference")
    ap.add_argument("--ref_sigma", type=float, default=0.05,
                    help="sensor-noise sigma for the weighted-catalog reference posterior")
    ap.add_argument("--ref_sweep", type=int, default=1,
                    help="1 = sigma-consistency sweep (dial + reference at 1/5/10%%, every 4th frame)")
    ap.add_argument("--direct_ckpt", default="Models/direct/direct_last.pt")
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--hetero_ckpt",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--som_codebook", default="Models/som_codebook.npz")
    ap.add_argument("--coupled_steps", type=int, default=50)
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=120)
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--near_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="Conditional DDPM/results/crps_reliability")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    lags = tuple(ck.get("lags", (13, 25))); data_std = float(ck.get("data_std") or 1.0)
    diff = VDiffusion(T=1000, device=device)

    net_c, dist_c, cch, _ = load_resid(args.corr_ckpt, device)
    net_d, cch_d = load_direct(args.direct_ckpt, device)
    assert cch == cch_d, "cond layouts differ"

    def opt_resid(path):                                   # optional model → skip if absent
        if os.path.exists(path):
            return load_resid(path, device)
        print(f"[skip: checkpoint not found — {path}]", flush=True)
        return None, False, None, (False, 0.0)
    net_n, dist_n, _, _ = opt_resid(args.noise5_ckpt)
    net_v3, dist_v3, _, _ = opt_resid(args.v3_ckpt)
    net_sg, dist_sg, _, sig_cfg = opt_resid(args.sigma_ckpt)

    # ---- classical baselines: GP (no ckpt), SOM (codebook), coupled_ff (incumbent) ----
    gp = GPAdapter(seed=args.seed)
    som = SOMAdapter(args.som_codebook) if os.path.exists(args.som_codebook) else None
    if som is None:
        print(f"[skip: SOM codebook not found — {args.som_codebook}]", flush=True)
    coupled_ok = os.path.exists(args.hetero_ckpt)
    if coupled_ok:
        cond_ch_c = ck.get("cond_ch", 10); ca = ck.get("args", {})
        coupled_net = IC.StreamFunctionUNet(in_ch=2, base_ch=ca.get("base_ch", 64),
            time_dim=ca.get("time_dim", 256), cond_ch=cond_ch_c).to(device)
        coupled_net.load_state_dict(ck["model"]); coupled_net.eval()
        ddpm = IC.DDPM(T=ca.get("T", 1000), beta_schedule=ca.get("schedule", "cosine"),
            device=device, noise_type=ca.get("noise_type", "div_free"),
            spectral_filter=ck.get("spectral_filter", None))
        het_net, hsm, hss, het_clip = load_hetero_magnitude_model(args.hetero_ckpt, device)
        sargs = argparse.Namespace(pred_type=ck.get("pred_type"),
            inference_steps=args.coupled_steps, capture_every=10 ** 9, n_ensemble=args.n_draws)
        n_obs_c = 3 if cond_ch_c <= 10 else 4
        n_prior = 2 * len(lags)
    else:
        print(f"[skip: hetero ckpt not found — {args.hetero_ckpt}; no coupled_ff]", flush=True)
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")
    print(f"device={device}  n={args.n_frames}x{args.n_draws}  steps={args.steps}", flush=True)

    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    ocean_t = torch.from_numpy(ocean)
    fields = ds.fields.cpu().numpy()                      # historical catalog for the analog baseline
    clim = fields.mean(axis=0).astype(np.float32) * ocean[None]   # catalog mean, for anomaly CC
    _pts = np.argwhere(STM._interior(ocean, 4))           # SAL length scale, once per mask
    sal_d = float(cdist(_pts[::7], _pts[::7]).max()) if len(_pts) > 1 else 1.0

    def resid_draws(net, use_dist, b, v_pred, pm, idx, sig=None, sig_value=None):
        parts = [b["cond"], torch.from_numpy(v_pred)]
        if use_dist:
            parts.append(torch.from_numpy(dist_channel(pm)[None]))
        if sig is not None and sig[0]:                     # sigma-dial: constant noise-level map
            H, W = pm.shape
            dial = args.sigma_eval if sig_value is None else sig_value
            parts.append(torch.full((1, H, W), dial / (sig[1] + 1e-8)))
        r = ddim_sample_residual(net, torch.cat(parts, 0).unsqueeze(0), ocean_t, diff,
                                 device, args.n_draws, args.steps, seed=idx)
        return [((v_pred + rr.cpu().numpy()) * ocean[None]).astype(np.float32) for rr in r]

    def direct_draws(net, b, idx):
        r = ddim_sample_residual(net, b["cond"].unsqueeze(0), ocean_t, diff,
                                 device, args.n_draws, args.steps, seed=idx)
        return [(rr.cpu().numpy() * ocean[None]).astype(np.float32) for rr in r]

    def anom(dr):                                         # draw - ensemble mean
        m = np.mean(dr, axis=0); return m, [d - m for d in dr]

    def build_methods(b, v_pred, pm, idx, true):
        """name -> ensemble (list of (2,H,W)). ONE-LINE EXTENSION POINT for new methods.
        EXTENSION: classical baselines (coupled/gp/som) return their own ensembles here via
        their adapters; deterministic ones return a single-member list (CRPS→MAE)."""
        d_c = resid_draws(net_c, dist_c, b, v_pred, pm, idx)
        d_dir = direct_draws(net_d, b, idx)
        m_c, _ = anom(d_c); _, a_dir = anom(d_dir)
        vp = (v_pred * ocean[None]).astype(np.float32)
        out = {
            "vcnn":            [vp],                                        # deterministic → MAE
            "kernel_analog":   kernel_analog_ensemble(fields, true, pm & ocean, ocean,
                                   int(ds.valid[idx]), lags, args.n_draws, 48,
                                   np.random.default_rng([9973, idx])),      # idea 1 baseline
            "corrdiff":        d_c,
            "direct":          d_dir,
            "hybrid":          [(m_c + a).astype(np.float32) for a in a_dir],
        }
        g_mu, g_sig = gp.predict(true, pm, ocean)                          # GP baseline
        out["gp"] = GPAdapter.sample(g_mu, g_sig, args.n_draws, idx, ocean)
        if som is not None:                                                # SOM baseline (deterministic)
            out["som"] = [som.predict(true, pm, ocean)]
        if coupled_ok:                                                     # incumbent shipped model
            ds.cond_ch = cond_ch_c
            b_c = IC.build_cond(ds, idx, args.path_steps, seed=idx)        # same seed → same path
            ds.cond_ch = cch
            cond_cp = project_prior_channels(b_c["cond"], n_obs_c, n_prior, ocean)
            _, _, members = IC.ensemble_infer(coupled_net, ddpm, cond_cp, land,
                                              sargs, device, base_seed=idx)
            mu_n, sig_n = predict_speed_mean_sigma(het_net, hsm, hss, land,
                                                   data_std, device, cond_cp, het_clip)
            dmag = coupled_magnitude(members, mu_n, sig_n, ocean)
            proj = [helmholtz_project(x, ocean) for x in dmag]
            div_part = (v_pred.astype(np.float64)
                        - helmholtz_project(v_pred.astype(np.float64), ocean)).astype(np.float32)
            out["coupled_ff"] = [((x + div_part) * ocean[None]).astype(np.float32) for x in proj]
        if net_n is not None:                                              # optional: noise5
            out["corrdiff+noise5"] = resid_draws(net_n, dist_n, b, v_pred, pm, idx)
        if net_v3 is not None:                                             # optional: v3 / hybrid_v3
            d_v3 = resid_draws(net_v3, dist_v3, b, v_pred, pm, idx)
            _, a_v3 = anom(d_v3)
            out["v3"] = d_v3
            out["hybrid_v3"] = [(m_c + a).astype(np.float32) for a in a_v3]
        if net_sg is not None:                                             # optional: sigma-dial (idea 2)
            out["corrdiff_sigma"] = resid_draws(net_sg, dist_sg, b, v_pred, pm, idx, sig=sig_cfg)
        return out

    def _pearson(a, b_):
        return float(np.corrcoef(a, b_)[0, 1])

    def _spread_map(mem):
        return np.sqrt(np.stack(mem, 0).var(0).sum(0))     # (H,W) vector std

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid), size=min(args.n_frames, len(ds.valid)), replace=False))
    rows = None
    ess_log = []                                           # (ess_raw, temper_T, ess_local_min)
    sweep = {0.01: [], args.ref_sigma: [], 0.10: []}       # sigma -> (r_refL, model_sp, ref_sp)
    for fi, idx in enumerate(idxs):
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true = b["target"].cpu().numpy()
        pm = b["path_mask"]; pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        near, far = near_far_masks(pm, ocean, args.near_k)
        v_pred = vcnn.predict(true, pm, ocean)
        methods = build_methods(b, v_pred, pm, idx, true)
        ref = weighted_reference_maps(fields, true, pm & ocean, ocean, int(ds.valid[idx]),
                                      lags, args.ref_sigma)
        ess_log.append((ref["ess_raw"], ref["temper_T"], ref["ess_local_min"]))
        if rows is None:
            rows = {m: [] for m in methods}
            conf = {m: [] for m, mem in methods.items() if len(mem) > 1}
            memcount = {m: len(mem) for m, mem in methods.items()}
        for name, mem in methods.items():
            row = score_ensemble(mem, true, ocean, data_std, near, far)
            row.update(score_structural(mem, true, ocean, land, pm, sal_d, clim))
            if len(mem) > 1:                               # spread-vs-reference consistency
                sp = _spread_map(mem)
                row["r_refG"] = _pearson(sp[ocean], ref["ref_std_global"][ocean])
                row["r_refL"] = _pearson(sp[ocean], ref["ref_std_local"][ocean])
            else:
                row["r_refG"] = row["r_refL"] = float("nan")
            rows[name].append(row)
            if name in conf:
                conf[name].append(err_sd(mem, true, ocean))
        if args.ref_sweep and net_sg is not None and fi % 4 == 0:   # sigma-consistency sweep
            sp5 = _spread_map(methods["corrdiff_sigma"])
            sweep[args.ref_sigma].append((_pearson(sp5[ocean], ref["ref_std_local"][ocean]),
                                          float(sp5[ocean].mean()),
                                          float(ref["ref_std_local"][ocean].mean())))
            for sgv in (0.01, 0.10):
                d_s = resid_draws(net_sg, dist_sg, b, v_pred, pm, idx, sig=sig_cfg, sig_value=sgv)
                ref_s = weighted_reference_maps(fields, true, pm & ocean, ocean,
                                                int(ds.valid[idx]), lags, sgv)
                sp_s = _spread_map(d_s)
                sweep[sgv].append((_pearson(sp_s[ocean], ref_s["ref_std_local"][ocean]),
                                   float(sp_s[ocean].mean()),
                                   float(ref_s["ref_std_local"][ocean].mean())))
        if (fi + 1) % 20 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    # ---- aggregate ----
    out_dir = os.path.join(_root, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    summary, curves = {}, {}
    for name, rr in rows.items():
        crps = float(np.mean([r["crps"] for r in rr]))
        energy = float(np.mean([r["energy"] for r in rr]))
        rmse = float(np.mean([r["rmse_ms"] for r in rr]))
        cov = {p: float(np.mean([r["cov"][p] for r in rr])) for p in LEVELS}
        n_members = memcount[name]
        ece = (float(np.mean([abs(cov[p] - p) for p in LEVELS])) if n_members > 1 else float("nan"))
        for k in ("crps_fair", "crps_pool4", "crps_pool8", "rmse_obs", "rmse_unobs"):
            summary.setdefault(name, {})[k] = float(np.nanmean([r[k] for r in rr]))
        summary[name] = dict(summary.get(name, {}), **dict(crps=crps, energy=energy, rmse_ms=rmse, ece=ece,
                             angle=float(np.mean([r["angle"] for r in rr])),
                             near=float(np.mean([r["near"] for r in rr])),
                             ssr=float(np.nanmean([r["ssr"] for r in rr])),
                             rank_ri=float(np.nanmean([r["rank_ri"] for r in rr])),
                             rank_out=float(np.nanmean([r["rank_out"] for r in rr])),
                             cov90=cov[0.9], n_members=n_members))
        for k in STRUCT_KEYS + ("r_refG", "r_refL"):       # structural + reference-consistency
            summary[name][k] = float(np.nanmean([r[k] for r in rr]))
        curves[name] = cov

    # ---- split-conformal calibration (the shipped step) ----
    postconf = {name: conformal_analysis(conf[name], data_std, LEVELS) for name in conf}

    order = sorted(summary, key=lambda m: summary[m]["crps_fair"])
    hdr = (f"{'method':<16}{'fCRPS':>9}{'RMSE':>8}{'RMSEobs':>9}{'RMSEun':>8}{'angle':>7}"
           f"{'SSR':>6}{'cov90':>7}{'width90':>9}")
    lines = ["# Canonical probabilistic-skill comparison "
             f"({args.n_frames} frames x {args.n_draws} draws, seed {args.seed})",
             "", "Metrics — CRPS m/s (proper score, deterministic==MAE; ranked by this), RMSE m/s, "
             "angle deg, near_% (per-draw obs consistency), SSR (spread-skill ratio, 1=calibrated), "
             "rankOut (rank-histogram outlier rate, 1=flat/ideal, >1=under-dispersed), rawECE "
             "(native miscalibration), width90 m/s (interval width AFTER conformal at matched 90% "
             "— sharpness-when-honest). SSR/rankOut/rawECE are RAW (pre-conformal); conformal drives "
             "SSR→1, rank→flat, ECE→0 for all. rank_ri also in CSV.", "", "```", hdr]
    print("\n" + hdr)
    for m in order:
        s = summary[m]; pc = postconf.get(m)
        pw = f"{pc['width90']:>9.4f}" if pc else f"{'--':>9}"
        ssr = f"{s['ssr']:>6.2f}" if np.isfinite(s['ssr']) else f"{'--':>6}"
        pc90 = f"{pc['cov90']:>7.3f}" if pc else f"{'--':>7}"
        ln = (f"{m:<16}{s['crps_fair']:>9.4f}{s['rmse_ms']:>8.4f}{s['rmse_obs']:>9.4f}"
              f"{s['rmse_unobs']:>8.4f}{s['angle']:>7.1f}{ssr}{pc90}{pw}")
        print(ln); lines.append(ln)
    lines.append("```")

    # ---- structural table (displacement-tolerant: answers "is the eddy there, roughly?") ----
    hdr2 = (f"{'method':<16}{'KEratio':>9}{'KEsmall':>9}{'specErr':>9}{'FSSskil':>9}"
            f"{'FSS_9':>7}{'eddyHit':>9}{'recAny':>8}{'SAL_S':>8}{'S_drw':>8}")
    lines += ["", "STRUCTURAL (mean field; no double penalty) — SAL on |vorticity| objects "
              "(Wernli 2008): S>0 = too blurry/flat, S<0 = too peaked, A = amplitude bias, "
              "L = normalized eddy-displacement (0=perfect). S_drw = per-draw SAL S (realistic "
              "draws stay ≈0 where the mean must blur). eddyHit = Okubo-Weiss eddy recall; "
              "modeDisp = eddy-core displacement (cells); EMD = optimal-transport feature "
              "distance; vecCorr = pointwise baseline for contrast.", "", "```", hdr2]
    print("\n" + hdr2)
    for m in order:
        s = summary[m]
        ln = (f"{m:<16}{s['ke_ratio']:>9.3f}{s['ke_ratio_small']:>9.3f}"
              f"{s['spec_logerr']:>9.3f}{s['fss_skilful']:>9.1f}{s['fss_9']:>7.3f}"
              f"{s['eddy_hit']:>9.3f}{s['eddyRec_any']:>8.3f}{s['sal_S']:>8.3f}"
              f"{s['sal_S_drw']:>8.3f}")
        print(ln); lines.append(ln)
    lines.append("```")

    # ---- ensemble eddy recall (object-level use of the whole ensemble, near/far honest split) ----
    hdr3 = (f"{'method':<16}{'SSIM':>7}{'anomCC':>8}{'poolC4':>8}{'poolC8':>8}"
            f"{'SAL_A':>7}{'A_drw':>7}{'recNear':>8}{'recFar':>8}{'EMD':>7}{'vecCorr':>8}")
    lines += ["", "ENSEMBLE EDDY RECALL — A_drw = per-draw SAL amplitude (vs mean-field sal_A: "
              "gap = averaging artifact, not model bias). eddyProb = mean probability the "
              "ensemble assigns to true eddies; rec_any/maj = truth eddies matched in >=1 / "
              ">=50% of draws; rec_near/far = any-draw recall for eddies within/beyond 10 "
              "cells of the observation path (far eddies are data-unconstrained — low far "
              "recall with high far uncertainty is the honest, desired behavior).",
              "", "```", hdr3]
    print("\n" + hdr3)
    for m in order:
        s = summary[m]
        ln = (f"{m:<16}{s['ssim']:>7.3f}{s['acc_cc']:>8.3f}{s['crps_pool4']:>8.4f}"
              f"{s['crps_pool8']:>8.4f}{s['sal_A']:>7.3f}{s['sal_A_drw']:>7.3f}"
              f"{s['eddyRec_any_near']:>8.3f}{s['eddyRec_any_far']:>8.3f}"
              f"{s['emd']:>7.2f}{s['vec_corr']:>8.3f}")
        print(ln); lines.append(ln)
    lines.append("```")

    # ---- weighted-catalog reference consistency (professor's idea 1, sigma-pinned) ----
    ess = np.array(ess_log)
    hdr4 = f"{'method':<18}{'r_refG':>9}{'r_refL':>9}"
    lines += ["", f"WEIGHTED-CATALOG REFERENCE (empirical posterior over ALL catalog fields, "
              f"likelihood weights with sigma={args.ref_sigma:.2f} — the sigma-dial pins the "
              f"bandwidth). r_refG/r_refL = corr(model spread map, reference spread map) for the "
              f"tempered-GLOBAL / LOCALIZED build (localized is the principled one). ESS "
              f"diagnostics — raw ESS median {np.median(ess[:,0]):.1f} (of ~{len(fields)-200} "
              f"fields; collapse if ~1), temper T median {np.median(ess[:,1]):.0f}, "
              f"min local ESS median {np.median(ess[:,2]):.1f}.", "", "```", hdr4]
    print("\n" + hdr4)
    for m in order:
        s = summary[m]
        ln = f"{m:<18}{s['r_refG']:>9.3f}{s['r_refL']:>9.3f}"
        print(ln); lines.append(ln)
    lines.append("```")
    if any(len(v) for v in sweep.values()):
        lines += ["", "SIGMA-CONSISTENCY SWEEP (dial + reference at same sigma; localized ref; "
                  "want: r stays high and both spreads widen together):", "", "```",
                  f"{'sigma':>7}{'r_refL':>9}{'model_spread':>14}{'ref_spread':>12}{'n':>4}"]
        print("\nSIGMA SWEEP (dial & reference co-varied):")
        for sgv in sorted(sweep):
            v = np.array(sweep[sgv])
            if not len(v):
                continue
            ln = (f"{sgv:>7.2f}{np.nanmean(v[:,0]):>9.3f}{np.nanmean(v[:,1]):>14.4f}"
                  f"{np.nanmean(v[:,2]):>12.4f}{len(v):>4}")
            print(ln); lines.append(ln)
        lines.append("```")

    # ---- reliability diagram: before (raw) vs after (conformal) ----
    png = os.path.join(out_dir, "reliability_diagram.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 6))
        ens = [m for m in order if summary[m]["n_members"] > 1]
        for ax, title, get in (
                (axL, "RAW (below diagonal = overconfident)", lambda m: [curves[m][p] for p in LEVELS]),
                (axR, "AFTER conformal (the shipped step)", lambda m: [postconf[m]["curve"][p] for p in LEVELS])):
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
            for m in ens:
                ax.plot(list(LEVELS), get(m), marker="o", ms=4, label=m)
            ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage")
            ax.set_title(title); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.suptitle("Reliability: conformal calibration puts every method on the diagonal")
        fig.tight_layout(); fig.savefig(png, dpi=150); plt.close(fig)
        lines += ["", f"Reliability diagram (raw | post-conformal): {png}"]
        print(f"\nwrote {png}")
    except Exception as e:  # noqa: BLE001
        print(f"[plot skipped: {e}]")

    with open(os.path.join(out_dir, "crps_reliability.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    import csv
    with open(os.path.join(out_dir, "crps_reliability.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "crps_ms", "crps_fair_ms", "crps_pool4", "crps_pool8",
                    "rmse_ms", "rmse_obs", "rmse_unobs", "energy_ms", "angle_deg", "near_pct",
                    "ssr", "rank_ri", "rank_out", "raw_ece", "post_cov90", "post_ece",
                    "post_width90_ms", *STRUCT_KEYS, "r_refG", "r_refL", "n_members"])
        for m in order:
            s = summary[m]; pc = postconf.get(m, {})
            w.writerow([m, s["crps"], s["crps_fair"], s["crps_pool4"], s["crps_pool8"],
                        s["rmse_ms"], s["rmse_obs"], s["rmse_unobs"], s["energy"], s["angle"], s["near"],
                        s["ssr"], s["rank_ri"], s["rank_out"], s["ece"],
                        pc.get("cov90", ""), pc.get("ece", ""), pc.get("width90", ""),
                        *[s[k] for k in STRUCT_KEYS], s["r_refG"], s["r_refL"], s["n_members"]])
    torch.save({"summary": summary, "curves": curves, "postconf": postconf,
                "levels": LEVELS, "ess_log": ess_log,
                "sigma_sweep": {str(k): v for k, v in sweep.items()},
                "config": vars(args)},
               os.path.join(out_dir, "crps_reliability.pt"))
    print(f"wrote {out_dir}/crps_reliability.{{md,csv,pt}}")
    print("CRPS_RELIABILITY_DONE")


if __name__ == "__main__":
    main()
