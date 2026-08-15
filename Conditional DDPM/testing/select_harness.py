"""
Neutral model-selection harness.

Goal: rank candidate models/inference-procedures on ONE shared metric panel so the
choice of "which one do we stick with" is a defensible artifact (selection.csv +
selection.md), not a judgement call. Built for the ICARA 2026 paper.

PHASE 1 (this file): the generative fusion-mode candidates that share the SAME
conditional stream-function diffusion prior. One diffusion ensemble is drawn per
frame and every candidate is a cheap post-processing of those raw members, so all
fusion variants are scored from a single (expensive) inference pass:
    none      raw diffusion magnitude
    replace   deterministic Magnitude-UNet speed  (no magnitude diversity)
    reinject  UNet mean speed x per-draw relative magnitude
    hetero    per-draw speed ~ N(mu,sigma^2) from HeteroMagnitudeUNet
    coupled   hetero mu/sigma applied to the diffusion's OWN magnitude anomaly
              (+ Helmholtz reprojection)  <- the shipped/incumbent pipeline

Metric panel (all mean +- std over frames):
  Accuracy    rmse% (all / near-path / far-field), angle deg, MSE (m/s)^2   [near/far
              split is the key axis given the clustered-samples framing]
  Physical    mean |divergence| (central-diff, interior ocean)
  Uncertainty-shape   r_angle / r_magnitude / r_overall  (spread vs empirical analog)
  Uncertainty-calib   CRPS, energy-score, coverage@50/80/90, spread-skill ratio,
                      spread-error corr        (from selection_metrics; the pillar)
  Eddies      localization hit-rate + false positives (Okubo-Weiss, vs truth field)
  Cost        seconds / frame (shared diffusion pass)

PHASE 2 extension point: to add a fully-independent candidate (unconditional
DDPM+DPS, VCNN, GP, the EDM rebuild), implement a function
    sample(frame_idx, path_mask, n_draws) -> list[np.ndarray (2,H,W)]
and register it in INDEPENDENT_CANDIDATES; the scoring/aggregation below is
family-agnostic. Deterministic baselines return a 1-element list and are scored
only on the columns they can populate (accuracy / divergence / eddies).

Usage (from repo root):
  .venv/bin/python "Conditional DDPM/testing/select_harness.py" \
      --n_frames 40 --n_draws 40 --inference_steps 100 --split 2 --seed 0
Smoke:
  .venv/bin/python "Conditional DDPM/testing/select_harness.py" \
      --n_frames 2 --n_draws 3 --inference_steps 20
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.join(_root, "utils"), os.path.join(_root, "Eddies"),
           os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC  # noqa: E402
import selection_metrics as SM  # noqa: E402
from _probe_calib_mag import (  # noqa: E402
    pcorr, directional_spread, vector_spread, magnitude_spread,
    load_magnitude_model, predict_speed_norm, apply_unet_magnitude,
    helmholtz_project, EPS,
)
from _probe_calib_all import (  # noqa: E402
    load_hetero_magnitude_model, predict_speed_mean_sigma,
    coupled_magnitude, hetero_magnitude, reinject_magnitude,
)

try:
    from find_eddies import detect_eddies
    _HAVE_EDDIES = True
except Exception as _e:  # scipy/import issue -> skip eddy metric, don't crash
    _HAVE_EDDIES = False
    _EDDY_ERR = str(_e)

FUSION_CANDIDATES = ["none", "replace", "reinject", "hetero", "coupled"]


# --------------------------------------------------------------------------- #
# metric helpers
# --------------------------------------------------------------------------- #
def near_far_masks(path_mask, ocean, near_k):
    """Split ocean cells into near-path (<= near_k cells from the path) and far."""
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(~path_mask)
    near = ocean & (dist <= near_k)
    far = ocean & (dist > near_k)
    return near, far


def _rmse_pct(draws, true, mask):
    if mask.sum() == 0:
        return float("nan")
    tu, tv = true[0][mask], true[1][mask]
    trms = np.sqrt((tu ** 2 + tv ** 2).mean()) + EPS
    vals = [np.sqrt(((m[0][mask] - tu) ** 2 + (m[1][mask] - tv) ** 2).mean()) / trms
            for m in draws]
    return float(100.0 * np.mean(vals))


def _angle_deg(mean_field, true, mask):
    if mask.sum() == 0:
        return float("nan")
    pu, pv = mean_field[0][mask], mean_field[1][mask]
    tu, tv = true[0][mask], true[1][mask]
    pm = np.sqrt(pu ** 2 + pv ** 2) + EPS
    tm = np.sqrt(tu ** 2 + tv ** 2) + EPS
    cos = np.clip((pu / pm) * (tu / tm) + (pv / pm) * (tv / tm), -1, 1)
    return float(np.degrees(np.arccos(cos)).mean())


def accuracy_metrics(draws, true, ocean, near, far, data_std):
    mean_field = np.mean(draws, axis=0)
    mse = float(((mean_field - true) ** 2)[:, ocean].mean()) * data_std ** 2
    return {
        "rmse_all_pct":  _rmse_pct(draws, true, ocean),
        "rmse_near_pct": _rmse_pct(draws, true, near),
        "rmse_far_pct":  _rmse_pct(draws, true, far),
        "angle_all_deg":  _angle_deg(mean_field, true, ocean),
        "angle_near_deg": _angle_deg(mean_field, true, near),
        "angle_far_deg":  _angle_deg(mean_field, true, far),
        "mse_m2": mse,
    }


def mean_abs_div(field, ocean):
    """Central-difference |div| over interior ocean cells. axis0=x(u), axis1=y(v)."""
    u, v = field[0], field[1]
    dudx = np.zeros_like(u); dvdy = np.zeros_like(v)
    dudx[1:-1, :] = (u[2:, :] - u[:-2, :]) * 0.5
    dvdy[:, 1:-1] = (v[:, 2:] - v[:, :-2]) * 0.5
    div = dudx + dvdy
    interior = ocean.copy()
    interior[[0, -1], :] = False; interior[:, [0, -1]] = False
    return float(np.abs(div)[interior].mean()) if interior.any() else float("nan")


def eddy_score(mean_field, true, land, match_dist=5.0):
    """Recall of truth eddies recovered by the prediction (same polarity, within
    match_dist cells) + false-positive count. Returns dict; NaN if unavailable."""
    if not _HAVE_EDDIES:
        return {"eddy_hit_rate": float("nan"), "eddy_n_truth": float("nan"),
                "eddy_fp": float("nan")}
    pe = detect_eddies(mean_field[0], mean_field[1], land)
    te = detect_eddies(true[0], true[1], land)
    used, matched = set(), 0
    for t in te:
        best, bd = None, match_dist + 1e-9
        for i, p in enumerate(pe):
            if i in used or p["type"] != t["type"]:
                continue
            d = float(np.hypot(p["center_x"] - t["center_x"],
                               p["center_y"] - t["center_y"]))
            if d < bd:
                bd, best = d, i
        if best is not None:
            matched += 1; used.add(best)
    hit = matched / len(te) if te else float("nan")
    return {"eddy_hit_rate": hit, "eddy_n_truth": float(len(te)),
            "eddy_matched": float(matched), "eddy_fp": float(len(pe) - matched)}


def empirical_neighbours(fields, true_np, pm_ocean, ocean_np, src_f, lags,
                         n_emp, guard, min_sep, prior_weight, n_ocean, N):
    """Nearest real frames matched on observed path cells + temporal priors,
    with temporal guard/min_sep. Returns [true] + neighbour fields (the empirical
    neighbour-posterior sample). Mirrors the validated _probe_calib_all logic."""
    obs_src = true_np[:, pm_ocean]; obs_all = fields[:, :, pm_ocean]
    npath = max(int(pm_ocean.sum()), 1)
    dist = ((obs_all - obs_src[None]) ** 2).sum(axis=(1, 2)) / (2 * npath)
    src_priors = np.concatenate([fields[src_f - L] for L in lags], axis=0)
    src_p_ocean = src_priors[:, ocean_np]; max_lag = max(lags)
    prior_dist = np.full(N, np.inf, dtype=np.float64)
    f_idx = np.arange(max_lag, N)
    acc = np.zeros(f_idx.shape[0], dtype=np.float64); c = 0
    for li, L in enumerate(lags):
        cand = fields[f_idx - L][:, :, ocean_np]
        ref = src_p_ocean[2 * li:2 * li + 2]
        acc += ((cand - ref[None]) ** 2).sum(axis=(1, 2)); c += 2
    prior_dist[f_idx] = acc / (c * n_ocean)
    dist = dist + prior_weight * prior_dist
    order = np.argsort(dist); picks = []
    for f in order:
        f = int(f)
        if not np.isfinite(dist[f]) or abs(f - src_f) <= guard:
            continue
        if any(abs(f - p) < min_sep for p in picks):
            continue
        picks.append(f)
        if len(picks) == n_emp - 1:
            break
    return [true_np] + [fields[f] for f in picks]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--mag_checkpoint", default="Models/Cond_Magnitude_UNet.pt")
    ap.add_argument("--hetero_checkpoint",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--pickle", default="Datasets/pickles/data_divfree_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=40)
    ap.add_argument("--n_draws", type=int, default=40)
    ap.add_argument("--inference_steps", type=int, default=100)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--n_emp", type=int, default=40)
    ap.add_argument("--guard", type=int, default=48)
    ap.add_argument("--min_sep", type=int, default=12)
    ap.add_argument("--prior_weight", type=float, default=1.0)
    ap.add_argument("--near_k", type=int, default=3,
                    help="cells within near_k of the path count as near-field")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidates", nargs="+", default=FUSION_CANDIDATES,
                    choices=FUSION_CANDIDATES)
    ap.add_argument("--rank_key", default="r_overall",
                    help="metric to sort the summary table by (desc)")
    ap.add_argument("--out_dir", default="Conditional DDPM/results/selection")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    pred_type = ckpt.get("pred_type"); ca = ckpt.get("args", {})
    lags = tuple(ckpt.get("lags", (13, 25))); cond_ch = ckpt.get("cond_ch", 10)
    data_std = float(ckpt.get("data_std") or 1.0)
    print(f"device={device}  model={os.path.basename(args.checkpoint)} "
          f"ep={ckpt.get('epoch')} pred={pred_type}")
    print(f"candidates={args.candidates}  n_frames={args.n_frames} "
          f"n_draws={args.n_draws} steps={args.inference_steps} "
          f"eddies={'on' if _HAVE_EDDIES else 'OFF ('+_EDDY_ERR+')'}")

    ds = IC.ConditionalOceanDataset(
        args.pickle, split=args.split, lags=lags,
        data_mean=ckpt.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cond_ch
    land_np = ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land_np
    n_ocean = max(int(ocean_np.sum()), 1)
    fields = ds.fields.cpu().numpy(); N = fields.shape[0]

    model = IC.StreamFunctionUNet(in_ch=2, base_ch=ca.get("base_ch", 64),
        time_dim=ca.get("time_dim", 256), cond_ch=cond_ch).to(device)
    model.load_state_dict(ckpt["model"]); model.eval()
    diffusion = IC.DDPM(T=ca.get("T", 1000), beta_schedule=ca.get("schedule", "cosine"),
        device=device, noise_type=ca.get("noise_type", "div_free"),
        spectral_filter=ckpt.get("spectral_filter", None))

    need_mag = any(c in ("replace", "reinject") for c in args.candidates)
    need_het = any(c in ("hetero", "coupled") for c in args.candidates)
    mag_net = sm = ss = None
    het_net = hsm = hss = het_clip = None
    if need_mag:
        mag_net, sm, ss = load_magnitude_model(args.mag_checkpoint, device)
    if need_het:
        het_net, hsm, hss, het_clip = load_hetero_magnitude_model(
            args.hetero_checkpoint, device)

    sargs = argparse.Namespace(pred_type=pred_type,
        inference_steps=args.inference_steps, capture_every=10 ** 9,
        n_ensemble=args.n_draws)

    rng0 = np.random.default_rng(args.seed)
    n_valid = len(ds.valid)
    k = min(args.n_frames, n_valid)
    idxs = sorted(int(x) for x in rng0.choice(n_valid, size=k, replace=False))
    print(f"frames: {k} of {n_valid} (seed={args.seed})\n")

    rows = []  # per (frame, candidate)
    for fi, idx in enumerate(idxs):
        t0 = time.time()
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true_np = b["target"].cpu().numpy()
        pm = b["path_mask"]
        pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        pm_ocean = pm & ocean_np
        src_f = int(ds.valid[idx])
        cov = 100.0 * pm_ocean.sum() / n_ocean
        near, far = near_far_masks(pm, ocean_np, args.near_k)

        empirical = empirical_neighbours(fields, true_np, pm_ocean, ocean_np,
                                         src_f, lags, args.n_emp, args.guard,
                                         args.min_sep, args.prior_weight, n_ocean, N)
        ang_emp = directional_spread(empirical, ocean_np)
        mag_emp = magnitude_spread(empirical, ocean_np, "abs")
        all_emp = vector_spread(empirical, ocean_np, "abs")

        # single (expensive) diffusion pass, shared by every fusion candidate
        _, _, members = IC.ensemble_infer(model, diffusion, b["cond"], land_np,
                                          sargs, device, base_seed=idx)
        infer_s = time.time() - t0
        ang_mod = directional_spread(members, ocean_np)  # magnitude-invariant
        r_angle = pcorr(ang_emp[ocean_np], ang_mod[ocean_np])
        spd_phys = np.sqrt((true_np ** 2).sum(axis=0)) * data_std

        for cand in args.candidates:
            if cand == "none":
                draws = [m.astype(np.float32) for m in members]
            elif cand == "replace":
                spn = predict_speed_norm(mag_net, sm, ss, spd_phys, pm, land_np,
                                         data_std, device, cond=b["cond"])
                draws = apply_unet_magnitude(members, spn, ocean_np)
            elif cand == "reinject":
                spn = predict_speed_norm(mag_net, sm, ss, spd_phys, pm, land_np,
                                         data_std, device, cond=b["cond"])
                draws = reinject_magnitude(members, spn, ocean_np)
            elif cand == "hetero":
                mu_n, sig_n = predict_speed_mean_sigma(
                    het_net, hsm, hss, land_np, data_std, device, b["cond"], het_clip)
                draws = hetero_magnitude(members, mu_n, sig_n, ocean_np, idx)
            elif cand == "coupled":
                mu_n, sig_n = predict_speed_mean_sigma(
                    het_net, hsm, hss, land_np, data_std, device, b["cond"], het_clip)
                draws = coupled_magnitude(members, mu_n, sig_n, ocean_np)
                draws = [helmholtz_project(d, ocean_np) for d in draws]

            row = {"frame": src_f, "candidate": cand, "cov_pct": cov,
                   "infer_s": infer_s if cand == args.candidates[0] else 0.0}
            row.update(accuracy_metrics(draws, true_np, ocean_np, near, far, data_std))
            row["mean_abs_div"] = mean_abs_div(np.mean(draws, axis=0), ocean_np)
            row["r_angle"] = r_angle
            row["r_mag"] = pcorr(mag_emp[ocean_np],
                                 magnitude_spread(draws, ocean_np, "abs")[ocean_np])
            row["r_overall"] = pcorr(all_emp[ocean_np],
                                     vector_spread(draws, ocean_np, "abs")[ocean_np])
            row.update(SM.all_uncertainty_metrics(draws, true_np, ocean_np))
            row.update(eddy_score(np.mean(draws, axis=0), true_np, land_np))
            rows.append(row)

        print(f"[{fi+1}/{k}] frame {src_f}  cov {cov:.1f}%  {infer_s:.1f}s/pass  "
              f"r_angle {r_angle:+.3f}")

    # ---- aggregate + write ----
    metric_keys = [key for key in rows[0].keys()
                   if key not in ("frame", "candidate")]
    summary = {}
    with np.errstate(invalid="ignore"):
        import warnings
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for cand in args.candidates:
            crows = [r for r in rows if r["candidate"] == cand]
            summary[cand] = {mk: (float(np.nanmean([r[mk] for r in crows])),
                                  float(np.nanstd([r[mk] for r in crows])))
                             for mk in metric_keys}
            # pooled eddy hit-rate (matched/total across frames) — robust to the
            # many frames that contain zero eddies, unlike a mean of per-frame rates
            tot_t = sum(r["eddy_n_truth"] for r in crows
                        if np.isfinite(r["eddy_n_truth"]))
            tot_m = sum(r["eddy_matched"] for r in crows
                        if np.isfinite(r.get("eddy_matched", float("nan"))))
            summary[cand]["eddy_hit_rate_pooled"] = (
                (tot_m / tot_t if tot_t else float("nan")), 0.0)

    per_csv = os.path.join(args.out_dir, "selection.csv")
    with open(per_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "candidate"] + metric_keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    sum_csv = os.path.join(args.out_dir, "selection_summary.csv")
    with open(sum_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate"] + [f"{mk}_mean" for mk in metric_keys]
                   + [f"{mk}_std" for mk in metric_keys])
        for cand in args.candidates:
            s = summary[cand]
            w.writerow([cand] + [s[mk][0] for mk in metric_keys]
                       + [s[mk][1] for mk in metric_keys])

    # ranked markdown (headline columns)
    head = ["r_angle", "r_mag", "r_overall", "spread_error_corr", "cov_uv_90",
            "crps_uv", "energy_score", "spread_skill_ratio", "rmse_near_pct",
            "rmse_far_pct", "angle_all_deg", "mean_abs_div", "eddy_hit_rate"]
    head = [h for h in head if h in metric_keys]
    rank = args.rank_key if args.rank_key in metric_keys else "r_overall"
    order = sorted(args.candidates, key=lambda c: summary[c][rank][0], reverse=True)
    md = os.path.join(args.out_dir, "selection.md")
    with open(md, "w") as f:
        f.write(f"# Model selection — {k} frames x {args.n_draws} draws, "
                f"{args.inference_steps} steps (split {args.split}, seed {args.seed})\n\n")
        f.write(f"Ranked by **{rank}** (desc). r_angle is identical across fusion "
                f"modes (angle spread is magnitude-invariant). Values are mean over "
                f"frames.\n\n")
        f.write("| candidate | " + " | ".join(head) + " |\n")
        f.write("|" + "---|" * (len(head) + 1) + "\n")
        for c in order:
            cells = [f"{summary[c][h][0]:+.3f}" if abs(summary[c][h][0]) < 10
                     else f"{summary[c][h][0]:.2f}" for h in head]
            f.write(f"| {c} | " + " | ".join(cells) + " |\n")

    print(f"\nRanked by {rank}:")
    for c in order:
        print(f"  {c:9s}  r_overall={summary[c]['r_overall'][0]:+.3f} "
              f"spread_err_corr={summary[c]['spread_error_corr'][0]:+.3f} "
              f"cov90={summary[c]['cov_uv_90'][0]:.2f} "
              f"crps_uv={summary[c]['crps_uv'][0]:.4f} "
              f"rmse_far%={summary[c]['rmse_far_pct'][0]:.0f} "
              f"eddy_hit(pooled)={summary[c]['eddy_hit_rate_pooled'][0]:.2f}")
    print(f"\nwrote:\n  {per_csv}\n  {sum_csv}\n  {md}")


if __name__ == "__main__":
    main()
