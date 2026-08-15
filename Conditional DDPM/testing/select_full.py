"""
FULL model comparison — every candidate family, one metric panel, dual ground truth.
This generates the paper's model-selection table (ICARA 2026).

Candidates
----------
Generative (share ONE conditional stream-fn diffusion pass per frame):
    none / replace / reinject / hetero / coupled      (fusion modes)
    hetero_ff / coupled_ff                            (+ full-field Helmholtz
        recombination: adds the divergent component extracted from the V-CNN
        prediction — the raw-world variant shipped in DDPMLibrary)
Single-model:
    edm            (EDM-v2 stream-fn diffusion, div-free noise, 32-step Heun)
Baselines:
    vcnn           (DDPMLibrary benchmarked V-CNN — deterministic)
    gp             (Matern-2.5 GP per component — the classical IPP incumbent;
                    posterior mu/sigma -> cell-independent draws, so it competes
                    on the same per-cell uncertainty metrics)

Protocol (deployment-realistic)
-------------------------------
* Observations are taken from the RAW (unprojected) field — a robot measures real
  currents, divergent component included. Same path (seed=frame idx) for all models.
* Stream-fn diffusion models receive Leray-PROJECTED temporal priors (exactly what
  DDPMLibrary does in deployment via project_priors=True); obs channels stay raw.
* PRIMARY truth = RAW field. SECONDARY columns (suffix _df) = div-free truth.
* Empirical neighbour-posterior (for the r_* spread correlations) is computed in
  raw space.
* Eddy metric: Okubo-Weiss detection on EACH draw (sharp, full-magnitude fields),
  hit-rate pooled over draws x frames — NOT on the blurred ensemble mean.

Usage (from repo root; ~10-20 s/frame on CUDA):
  python "Conditional DDPM/testing/select_full.py" --n_frames 200 --n_draws 20
Smoke:
  python "Conditional DDPM/testing/select_full.py" --n_frames 2 --n_draws 4 \
      --coupled_steps 20 --edm_steps 12
"""
import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.dirname(_here), os.path.join(_root, "Utils"),
           os.path.join(_root, "utils"), os.path.join(_root, "Eddies"),
           os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC                                    # noqa: E402
import selection_metrics as SM                             # noqa: E402
import train_edm as EDM                                    # noqa: E402
from select_harness import (accuracy_metrics, mean_abs_div,  # noqa: E402
                            near_far_masks, empirical_neighbours)
from baseline_adapters import VCNNAdapter, GPAdapter, SOMAdapter  # noqa: E402
from _probe_calib_mag import (pcorr, directional_spread, magnitude_spread,  # noqa: E402
                              vector_spread, helmholtz_project, EPS)
from _probe_calib_all import (load_hetero_magnitude_model,  # noqa: E402
                              predict_speed_mean_sigma, coupled_magnitude,
                              hetero_magnitude, reinject_magnitude)
from _probe_calib_mag import load_magnitude_model, predict_speed_norm, \
    apply_unet_magnitude                                    # noqa: E402
from model import StreamFunctionUNet, UNet                  # noqa: E402
from train_corrdiff import VDiffusion, ddim_sample_residual  # noqa: E402
from train_corrdiff_v2 import dist_channel                   # noqa: E402
import structural_metrics as STM                             # noqa: E402  (Downloads/metrics.py)

try:
    from find_eddies import detect_eddies
    _HAVE_EDDIES = True
except Exception:
    _HAVE_EDDIES = False

GENERATIVE = ["none", "replace", "reinject", "hetero", "coupled",
              "hetero_ff", "coupled_ff", "vcnn_centered", "som_centered",
              "corrdiff", "direct", "hybrid", "edm", "gp"]
DETERMINISTIC = ["vcnn", "som"]
ALL_CANDIDATES = GENERATIVE + DETERMINISTIC

# Published / classical incumbents we benchmark against (vs. our diffusion models).
BASELINES = {"vcnn", "som", "gp"}
MAIN = "hybrid"                                    # our headline model (CorrDiff mean + direct anomalies)


def family(cand):
    return "baseline" if cand in BASELINES else ("ours" if cand == MAIN else "ablation")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def project_prior_channels(cond, n_obs_ch, n_prior_ch, ocean_np):
    """Leray-project ONLY the temporal-prior channels of a conditioning stack
    (deployment behavior of DDPMLibrary's project_priors=True). cond: (C,H,W)."""
    c = cond.clone()
    arr = c.numpy()
    for k in range(n_prior_ch // 2):
        sl = slice(n_obs_ch + 2 * k, n_obs_ch + 2 * k + 2)
        arr[sl] = helmholtz_project(arr[sl].astype(np.float64), ocean_np)
    return torch.from_numpy(arr.astype(np.float32))


def eddy_per_draw(draws, true, land, match_dist=5.0):
    """Okubo-Weiss eddy recall/FPs, detected on EACH draw and pooled.
    Returns totals so hit-rate can be pooled across frames (robust to the many
    frames with zero truth eddies)."""
    if not _HAVE_EDDIES:
        return {"eddy_matched": np.nan, "eddy_truth_total": np.nan, "eddy_fp": np.nan}
    te = detect_eddies(true[0], true[1], land)
    matched_total = fp_total = 0
    for d in draws:
        pe = detect_eddies(d[0], d[1], land)
        used = set()
        m = 0
        for t in te:
            best, bd = None, match_dist + 1e-9
            for i, p in enumerate(pe):
                if i in used or p["type"] != t["type"]:
                    continue
                dd = float(np.hypot(p["center_x"] - t["center_x"],
                                    p["center_y"] - t["center_y"]))
                if dd < bd:
                    bd, best = dd, i
            if best is not None:
                m += 1
                used.add(best)
        matched_total += m
        fp_total += len(pe) - m
    n = max(len(draws), 1)
    return {"eddy_matched": matched_total / n,
            "eddy_truth_total": float(len(te)),
            "eddy_fp": fp_total / n}


_STM_EXC = {}                # tally of swallowed structural-metric exceptions (visibility)


def structural_per_draw(draws, true, ocean):
    """Displacement-aware structural metrics (Downloads/metrics.py) scored on EACH
    draw vs truth, then averaged — same philosophy as the eddy metric (sharp,
    full-magnitude fields, NOT the blurred ensemble mean, which would unfairly favor
    over-smoothed reconstructions). Robust to empty feature sets (-> NaN).

    Directions: vec_corr up=better; hausdorff/mode_disp/emd down=better (grid cells);
    mode_iou up=better (eddy-core overlap)."""
    tu, tv = true[0], true[1]
    vc, hd, iou, disp, emd = [], [], [], [], []
    for d in draws:
        du, dv = d[0], d[1]
        for lst, fn in ((vc, lambda: STM.vector_correlation(du, dv, tu, tv, ocean)),
                        (hd, lambda: STM.hausdorff_distance(du, dv, tu, tv, ocean)),
                        (emd, lambda: STM.emd_distance(du, dv, tu, tv, ocean))):
            try:
                lst.append(float(fn()))
            except Exception as e:
                lst.append(np.nan); _STM_EXC[type(e).__name__] = _STM_EXC.get(type(e).__name__, 0) + 1
        try:
            ms = STM.mode_score(du, dv, tu, tv, ocean)
            iou.append(float(ms["iou"])); disp.append(float(ms["displacement"]))
        except Exception as e:
            iou.append(np.nan); disp.append(np.nan)
            _STM_EXC[type(e).__name__] = _STM_EXC.get(type(e).__name__, 0) + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # all-NaN slice -> NaN, expected
        return {"vec_corr": float(np.nanmean(vc)), "hausdorff": float(np.nanmean(hd)),
                "mode_iou": float(np.nanmean(iou)), "mode_disp": float(np.nanmean(disp)),
                "emd": float(np.nanmean(emd))}


def score(draws, true_raw, true_df, ocean, near, far, data_std, land,
          emp_maps, deterministic=False):
    """Full metric row for one candidate on one frame. Uncertainty metrics are
    NaN for deterministic (single-prediction) candidates — they have no ensemble,
    which is precisely the paper's argument for generative models."""
    row = {}
    row.update(accuracy_metrics(draws, true_raw, ocean, near, far, data_std))
    mean_field = np.mean(draws, axis=0)
    row["mean_abs_div"] = mean_abs_div(mean_field, ocean)
    # secondary: against the div-free truth
    row["rmse_all_pct_df"] = accuracy_metrics(draws, true_df, ocean, near, far,
                                              data_std)["rmse_all_pct"]
    if deterministic:
        for k in ("r_angle", "r_mag", "r_overall"):
            row[k] = np.nan
        row.update({k: np.nan for k in SM.all_uncertainty_metrics(
            [true_raw, true_raw], true_raw, ocean)})  # keys only
    else:
        ang_emp, mag_emp, all_emp = emp_maps
        row["r_angle"] = pcorr(ang_emp[ocean],
                               directional_spread(draws, ocean)[ocean])
        row["r_mag"] = pcorr(mag_emp[ocean],
                             magnitude_spread(draws, ocean, "abs")[ocean])
        row["r_overall"] = pcorr(all_emp[ocean],
                                 vector_spread(draws, ocean, "abs")[ocean])
        row.update(SM.all_uncertainty_metrics(draws, true_raw, ocean))
    row.update(eddy_per_draw(draws, true_raw, land))
    row.update(structural_per_draw(draws, true_raw, ocean))
    return row


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--mag_ckpt", default="Models/Cond_Magnitude_UNet.pt")
    ap.add_argument("--hetero_ckpt",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--edm_ckpt", default="Models/edm_v2/edm_last.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models",
                    help="dir containing the copied DDPMLibrary vcnn.py")
    ap.add_argument("--som_codebook", default="Models/som_codebook.npz")
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--direct_ckpt", default="Models/direct/direct_last.pt")
    ap.add_argument("--corrdiff_steps", type=int, default=50)
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--df_pickle", default="Datasets/pickles/data_divfree_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=200)
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--coupled_steps", type=int, default=50)
    ap.add_argument("--edm_steps", type=int, default=32)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--n_emp", type=int, default=40)
    ap.add_argument("--guard", type=int, default=48)
    ap.add_argument("--min_sep", type=int, default=12)
    ap.add_argument("--prior_weight", type=float, default=1.0)
    ap.add_argument("--near_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidates", nargs="+", default=ALL_CANDIDATES,
                    choices=ALL_CANDIDATES)
    ap.add_argument("--out_dir", default="Conditional DDPM/results/selection_full")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    os.makedirs(args.out_dir, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")

    # ---- coupled stream-fn diffusion (the generative engine) ----
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    pred_type = ck.get("pred_type"); ca = ck.get("args", {})
    lags = tuple(ck.get("lags", (13, 25)))
    cond_ch_c = ck.get("cond_ch", 10)
    data_std = float(ck.get("data_std") or 1.0)

    # RAW dataset = obs source + primary truth; DF dataset = secondary truth.
    # SAME normalization constant so every model lives in one unit system.
    ds = IC.ConditionalOceanDataset(
        args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds_df = IC.ConditionalOceanDataset(
        args.df_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    assert len(ds.valid) == len(ds_df.valid) and \
        list(ds.valid[:50]) == list(ds_df.valid[:50]), \
        "raw / div-free pickles are not frame-aligned"
    land_np = ds.land_mask.cpu().numpy().astype(bool)
    assert (land_np == ds_df.land_mask.cpu().numpy().astype(bool)).all(), \
        "raw / div-free land masks differ"
    ocean_np = ~land_np; n_ocean = int(ocean_np.sum())
    fields_raw = ds.fields.cpu().numpy(); N = fields_raw.shape[0]
    fields_df = ds_df.fields.cpu().numpy()

    coupled_net = IC.StreamFunctionUNet(in_ch=2, base_ch=ca.get("base_ch", 64),
        time_dim=ca.get("time_dim", 256), cond_ch=cond_ch_c).to(device)
    coupled_net.load_state_dict(ck["model"]); coupled_net.eval()
    diffusion = IC.DDPM(T=ca.get("T", 1000), beta_schedule=ca.get("schedule", "cosine"),
        device=device, noise_type=ca.get("noise_type", "div_free"),
        spectral_filter=ck.get("spectral_filter", None))
    mag_net, sm_, ss_ = load_magnitude_model(args.mag_ckpt, device)
    het_net, hsm, hss, het_clip = load_hetero_magnitude_model(args.hetero_ckpt, device)

    # ---- EDM-v2 ----
    use_edm = "edm" in args.candidates
    if use_edm:
        ek = torch.load(args.edm_ckpt, map_location=device, weights_only=False)
        ea = ek.get("args", {}); cond_ch_e = ek["cond_ch"]
        sigma_data = float(ek["sigma_data"])
        edm_net = StreamFunctionUNet(in_ch=2, base_ch=ea.get("base_ch", 64),
            time_dim=ea.get("time_dim", 256), cond_ch=cond_ch_e).to(device)
        edm_net.load_state_dict(ek.get("ema", ek["model"])); edm_net.eval()
        edm_noise = EDM.make_noise_fn(spectral_filter=None)
        ocean_t = torch.from_numpy(ocean_np)

    # ---- CorrDiff (residual diffusion) / direct (anchor-free) / hybrid ----
    use_corrdiff = any(c in args.candidates for c in ("corrdiff", "hybrid"))
    use_direct = any(c in args.candidates for c in ("direct", "hybrid"))
    if use_corrdiff:
        dk = torch.load(args.corrdiff_ckpt, map_location=device, weights_only=False)
        cd_cond_ch = dk["cond_ch"]; cd_total = dk["total_cond"]; dda = dk.get("args", {})
        cd_use_dist = dk.get("use_dist", False)
        assert dk.get("mean_type", "vcnn") == "vcnn", \
            "select_full's corrdiff branch anchors on VCNN; got a non-vcnn mean_type ckpt"
        cd_net = UNet(in_ch=2 + cd_total, base_ch=dda.get("base_ch", 64),
                      time_dim=dda.get("time_dim", 256), out_ch=2).to(device)
        cd_net.load_state_dict(dk.get("ema", dk["model"])); cd_net.eval()
        cd_diff = VDiffusion(T=dda.get("T", 1000), device=device)
        ocean_t = torch.from_numpy(ocean_np)
    if use_direct:
        dd_ = torch.load(args.direct_ckpt, map_location=device, weights_only=False)
        dir_cond_ch = dd_["cond_ch"]; dad = dd_.get("args", {})
        if use_corrdiff:
            assert dir_cond_ch == cd_cond_ch, "corrdiff/direct cond layouts differ"
        dir_net = UNet(in_ch=2 + dir_cond_ch, base_ch=dad.get("base_ch", 64),
                       time_dim=dad.get("time_dim", 256), out_ch=2).to(device)
        dir_net.load_state_dict(dd_.get("ema", dd_["model"])); dir_net.eval()
        cd_diff = cd_diff if use_corrdiff else VDiffusion(T=dad.get("T", 1000), device=device)
        cd_cond_ch = cd_cond_ch if use_corrdiff else dir_cond_ch
        ocean_t = torch.from_numpy(ocean_np)

    # ---- baselines ----
    need_vcnn = any(c in args.candidates for c in
                    ("vcnn", "hetero_ff", "coupled_ff", "vcnn_centered", "corrdiff",
                     "direct", "hybrid"))
    vcnn = (VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")
            if need_vcnn else None)
    gp = GPAdapter(seed=args.seed) if "gp" in args.candidates else None
    som = (SOMAdapter(args.som_codebook)
           if any(c in args.candidates for c in ("som", "som_centered")) else None)

    n_obs_c = 3 if cond_ch_c <= 10 else 4      # legacy layout for coupled
    n_prior = 2 * len(lags)
    sargs = argparse.Namespace(pred_type=pred_type,
        inference_steps=args.coupled_steps, capture_every=10 ** 9,
        n_ensemble=args.n_draws)

    rng0 = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng0.choice(len(ds.valid),
                  size=min(args.n_frames, len(ds.valid)), replace=False))
    print(f"device={device}  frames={len(idxs)}  draws={args.n_draws}  "
          f"candidates={args.candidates}\n"
          f"data_std={data_std:.5f}  eddies={'on' if _HAVE_EDDIES else 'OFF'}")

    rows = []
    t_start = time.time()
    for fi, idx in enumerate(idxs):
        # ---- shared per-frame quantities (RAW obs, same path for everyone) ----
        ds.cond_ch = cond_ch_c
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true_raw = b["target"].cpu().numpy()
        src_f = int(ds.valid[idx])
        true_df = fields_df[src_f]
        pm = b["path_mask"]
        pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        pm_ocean = pm & ocean_np
        near, far = near_far_masks(pm, ocean_np, args.near_k)
        emp = empirical_neighbours(fields_raw, true_raw, pm_ocean, ocean_np, src_f,
                                   lags, args.n_emp, args.guard, args.min_sep,
                                   args.prior_weight, n_ocean, N)
        emp_maps = (directional_spread(emp, ocean_np),
                    magnitude_spread(emp, ocean_np, "abs"),
                    vector_spread(emp, ocean_np, "abs"))
        cond_c = project_prior_channels(b["cond"], n_obs_c, n_prior, ocean_np)

        # ---- one shared diffusion pass for all fusion modes ----
        gen_needed = [c for c in args.candidates if c in
                      ("none", "replace", "reinject", "hetero", "coupled",
                       "hetero_ff", "coupled_ff")]
        need_cff = any(c in args.candidates for c in ("vcnn_centered", "som_centered"))
        preds = {}
        if gen_needed or need_cff:
            _, _, members = IC.ensemble_infer(coupled_net, diffusion, cond_c,
                                              land_np, sargs, device, base_seed=idx)
            spd_phys = np.sqrt((true_raw ** 2).sum(axis=0)) * data_std
            mu_n, sig_n = predict_speed_mean_sigma(het_net, hsm, hss, land_np,
                                                   data_std, device, cond_c, het_clip)
            if "none" in gen_needed:
                preds["none"] = [m.astype(np.float32) for m in members]
            if {"replace", "reinject"} & set(gen_needed):
                spn = predict_speed_norm(mag_net, sm_, ss_, spd_phys, pm, land_np,
                                         data_std, device, cond=cond_c)
                if "replace" in gen_needed:
                    preds["replace"] = apply_unet_magnitude(members, spn, ocean_np)
                if "reinject" in gen_needed:
                    preds["reinject"] = reinject_magnitude(members, spn, ocean_np)
            if {"hetero", "hetero_ff"} & set(gen_needed):
                preds["hetero"] = hetero_magnitude(members, mu_n, sig_n, ocean_np, idx)
            if {"coupled", "coupled_ff"} & set(gen_needed) or need_cff:
                d = coupled_magnitude(members, mu_n, sig_n, ocean_np)
                preds["coupled"] = [helmholtz_project(x, ocean_np) for x in d]

        # ---- V-CNN prediction (baseline AND the divergent part for _ff) ----
        if need_vcnn:
            v_pred = vcnn.predict(true_raw, pm, ocean_np)
            div_part = (v_pred.astype(np.float64)
                        - helmholtz_project(v_pred.astype(np.float64), ocean_np))
            div_part = div_part.astype(np.float32)
            if "vcnn" in args.candidates:
                preds["vcnn"] = [v_pred]
            for base in ("hetero", "coupled"):
                if f"{base}_ff" in args.candidates and base in preds:
                    preds[f"{base}_ff"] = [(x + div_part).astype(np.float32)
                                           for x in preds[base]]
            # hybrid (post-hoc): VCNN accurate mean + our diffusion anomaly
            if "vcnn_centered" in args.candidates and "coupled" in preds:
                cff = [(x + div_part).astype(np.float32) for x in preds["coupled"]]
                cff_mean = np.mean(cff, axis=0)
                preds["vcnn_centered"] = [((v_pred + (c - cff_mean)) * ocean_np[None]).astype(np.float32)
                                          for c in cff]
            # CorrDiff (fully-trained): VCNN + residuals from the trained residual model.
            # Uses its OWN cond layout (cd_cond_ch, e.g. 11-ch) + VCNN field (+ dist channel).
            if use_corrdiff or use_direct:
                ds.cond_ch = cd_cond_ch
                b_cd = IC.build_cond(ds, idx, args.path_steps, seed=idx)
                ds.cond_ch = cond_ch_c                 # restore for next frame's coupled build
            draws_cd = draws_dir = None
            if use_corrdiff:
                parts = [b_cd["cond"], torch.from_numpy(v_pred)]
                if cd_use_dist:
                    parts.append(torch.from_numpy(dist_channel(pm)[None]))
                cond_aug = torch.cat(parts, dim=0).unsqueeze(0)
                res = ddim_sample_residual(cd_net, cond_aug, ocean_t, cd_diff, device,
                                           n_draws=args.n_draws, steps=args.corrdiff_steps, seed=idx)
                draws_cd = [((v_pred + r.cpu().numpy()) * ocean_np[None]).astype(np.float32)
                            for r in res]
                if "corrdiff" in args.candidates:
                    preds["corrdiff"] = draws_cd
            if use_direct:
                r_dir = ddim_sample_residual(dir_net, b_cd["cond"].unsqueeze(0), ocean_t, cd_diff,
                                             device, n_draws=args.n_draws,
                                             steps=args.corrdiff_steps, seed=idx)
                draws_dir = [(r.cpu().numpy() * ocean_np[None]).astype(np.float32) for r in r_dir]
                if "direct" in args.candidates:
                    preds["direct"] = draws_dir
            # hybrid (headline): CorrDiff ensemble mean + direct's anomalies
            if "hybrid" in args.candidates and draws_cd is not None and draws_dir is not None:
                cd_mean = np.mean(draws_cd, axis=0); dir_mean = np.mean(draws_dir, axis=0)
                preds["hybrid"] = [((cd_mean + (d - dir_mean)) * ocean_np[None]).astype(np.float32)
                                   for d in draws_dir]

        # ---- EDM ----
        if use_edm:
            ds.cond_ch = cond_ch_e
            b_e = IC.build_cond(ds, idx, args.path_steps, seed=idx)
            cond_e = project_prior_channels(b_e["cond"], 4, n_prior, ocean_np)
            et = EDM.edm_sample(edm_net, cond_e.unsqueeze(0), ocean_t, sigma_data,
                                device, edm_noise, n_draws=args.n_draws,
                                steps=args.edm_steps, seed=idx)
            preds["edm"] = [et[k].cpu().numpy().astype(np.float32)
                            for k in range(args.n_draws)]

        # ---- GP ----
        if gp is not None:
            g_mu, g_sig = gp.predict(true_raw, pm, ocean_np)
            preds["gp"] = GPAdapter.sample(g_mu, g_sig, args.n_draws, idx, ocean_np)

        # ---- SOM (deterministic single prediction) ----
        if som is not None:
            som_field = som.predict(true_raw, pm, ocean_np)
            if "som" in args.candidates:
                preds["som"] = [som_field]
            # neighborhood check: SOM mean + our diffusion anomaly (isolates the base
            # estimator vs vcnn_centered; div_part cancels in the anomaly)
            if "som_centered" in args.candidates and "coupled" in preds:
                c_mean = np.mean(preds["coupled"], axis=0)
                preds["som_centered"] = [((som_field + (c - c_mean)) * ocean_np[None]).astype(np.float32)
                                         for c in preds["coupled"]]

        # ---- score everything ----
        for cand in args.candidates:
            if cand not in preds:
                continue
            row = {"frame": src_f, "candidate": cand,
                   "cov_pct": 100.0 * pm_ocean.sum() / n_ocean}
            row.update(score(preds[cand], true_raw, true_df, ocean_np, near, far,
                             data_std, land_np, emp_maps,
                             deterministic=(cand in DETERMINISTIC)))
            rows.append(row)

        el = time.time() - t_start
        eta = el / (fi + 1) * (len(idxs) - fi - 1)
        print(f"[{fi+1}/{len(idxs)}] frame {src_f}  ({el:.0f}s elapsed, "
              f"eta {eta/60:.0f}m)", flush=True)

    # ---- aggregate ----
    if not rows:
        print("no candidates produced output — nothing to aggregate"); return
    if _STM_EXC:
        print(f"WARNING: structural metrics raised (swallowed -> NaN): {dict(_STM_EXC)}")
    metric_keys = [k for k in rows[0] if k not in ("frame", "candidate")]
    summary = {}
    for cand in args.candidates:
        cr = [r for r in rows if r["candidate"] == cand]
        if not cr:
            continue
        summary[cand] = {k: (float(np.nanmean([r[k] for r in cr])),
                             float(np.nanstd([r[k] for r in cr]))) for k in metric_keys}
        tt = np.nansum([r["eddy_truth_total"] for r in cr])
        mm = np.nansum([r["eddy_matched"] for r in cr])
        summary[cand]["eddy_hit_pooled"] = ((mm / tt if tt else np.nan), 0.0)

    with open(os.path.join(args.out_dir, "selection_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "candidate"] + metric_keys)
        w.writeheader()
        [w.writerow(r) for r in rows]
    with open(os.path.join(args.out_dir, "selection_full_summary.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        keys2 = metric_keys + ["eddy_hit_pooled"]
        w.writerow(["candidate"] + [f"{k}_mean" for k in keys2]
                   + [f"{k}_std" for k in keys2])
        for c, s in summary.items():
            w.writerow([c] + [s[k][0] for k in keys2] + [s[k][1] for k in keys2])

    head = ["energy_score", "crps_uv", "rmse_all_pct", "rmse_near_pct",
            "rmse_far_pct", "angle_all_deg", "rmse_all_pct_df", "r_overall",
            "cov_uv_90", "spread_skill_ratio", "mean_abs_div", "eddy_hit_pooled",
            "vec_corr", "hausdorff", "mode_iou", "mode_disp", "emd"]
    order = sorted(summary, key=lambda c: (np.inf if np.isnan(summary[c]["energy_score"][0])
                                           else summary[c]["energy_score"][0]))

    # ---- raw results dump (.pt) so nothing is lost / re-analyzable without re-running ----
    pt_path = os.path.join(args.out_dir, "selection_full.pt")
    torch.save({
        "rows": rows,                       # per-frame per-candidate metric dicts
        "summary": summary,                 # per-candidate {metric: (mean, std)}
        "metric_keys": metric_keys,
        "order": order,                     # ranking by energy score (best first)
        "family": {c: family(c) for c in summary},
        "baselines": sorted(BASELINES), "main": MAIN,
        "candidates": list(args.candidates),
        "config": {"n_frames": len(idxs), "n_draws": args.n_draws,
                   "path_steps": args.path_steps, "coupled_steps": args.coupled_steps,
                   "corrdiff_steps": args.corrdiff_steps, "edm_steps": args.edm_steps,
                   "split": args.split, "seed": args.seed, "data_std": data_std,
                   "frame_idxs": [int(ds.valid[i]) for i in idxs]},
        "args": vars(args),
    }, pt_path)

    md = os.path.join(args.out_dir, "selection_full.md")
    with open(md, "w") as f:
        f.write(f"# FULL model comparison — {len(idxs)} frames x {args.n_draws} draws "
                f"(split {args.split}, seed {args.seed}, {args.path_steps} known pixels)\n\n"
                f"PRIMARY truth = RAW field; `rmse_all_pct_df` = vs div-free truth. "
                f"Ranked by **energy_score** (vector CRPS; lower = better; NaN = "
                f"deterministic, no ensemble). `type`: baseline = classical/published "
                f"incumbent (VCNN/SOM/GP); ours = headline model; ablation = variant. "
                f"Structural metrics from metrics.py: `vec_corr` up=better; "
                f"`hausdorff`/`mode_disp`/`emd` (grid cells) down=better; `mode_iou` "
                f"(eddy-core overlap) up=better.\n\n")
        f.write("| candidate | type | " + " | ".join(head) + " |\n")
        f.write("|" + "---|" * (len(head) + 2) + "\n")
        for c in order:
            cells = []
            for h in head:
                v = summary[c][h][0]
                cells.append("—" if np.isnan(v) else
                             (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"))
            f.write(f"| {c} | {family(c)} | " + " | ".join(cells) + " |\n")

    print("\n=== RANKED BY ENERGY SCORE (lower better; NaN=deterministic) ===")
    for c in order:
        s = summary[c]
        tag = {"baseline": "[BASE]", "ours": "[OURS]", "ablation": "      "}[family(c)]
        print(f"  {tag} {c:13s} energy={s['energy_score'][0]:.3f} crps={s['crps_uv'][0]:.3f} "
              f"rmse={s['rmse_all_pct'][0]:.0f}/{s['rmse_near_pct'][0]:.0f}/"
              f"{s['rmse_far_pct'][0]:.0f}% ang={s['angle_all_deg'][0]:.0f}° "
              f"r_all={s['r_overall'][0]:+.2f} cov90={s['cov_uv_90'][0]:.2f} "
              f"div={s['mean_abs_div'][0]:.3f} eddy={s['eddy_hit_pooled'][0]:.2f}  |  "
              f"vcorr={s['vec_corr'][0]:+.2f} haus={s['hausdorff'][0]:.1f} "
              f"iou={s['mode_iou'][0]:.2f} disp={s['mode_disp'][0]:.1f} emd={s['emd'][0]:.1f}")
    print(f"\nBASELINES (classical/published incumbents) = {sorted(BASELINES)}")
    print(f"wrote {md}\nwrote {pt_path}")


if __name__ == "__main__":
    main()
