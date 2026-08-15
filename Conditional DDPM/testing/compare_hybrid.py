"""
Is there a better solution? CorrDiff-style hybrid vs the selected coupled_ff.

Candidates (all on identical frames/paths):
  coupled_ff      our selected model (generative mean + our uncertainty)
  vcnn_centered   VCNN's accurate mean + our diffusion anomaly as spread:
                      draw_k = vcnn_mean + (cff_k - mean(cff))
                  -> inherits VCNN accuracy, keeps our calibrated spread SHAPE
  vcnn            plain VCNN (deterministic, accuracy reference)

The question: does re-centering our ensemble on the accurate (but blurry, min-distortion)
VCNN mean beat coupled_ff on the energy score (which rewards accuracy AND calibration)?
If yes, the hybrid is a better solution. If no, coupled_ff is confirmed as the ceiling.
Reports the full panel + a PAIRED t-test on energy score (coupled_ff vs vcnn_centered).

  python "Conditional DDPM/testing/compare_hybrid.py" --n_frames 100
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
import selection_metrics as SM
from select_full import project_prior_channels
from select_harness import accuracy_metrics, near_far_masks, empirical_neighbours, mean_abs_div
from baseline_adapters import VCNNAdapter
from _probe_calib_mag import pcorr, vector_spread, helmholtz_project
from _probe_calib_all import (load_hetero_magnitude_model,
                              predict_speed_mean_sigma, coupled_magnitude)


def panel(draws, true, ocean, near, far, data_std, emp_vec, deterministic=False):
    row = accuracy_metrics(draws, true, ocean, near, far, data_std)
    row["mean_abs_div"] = mean_abs_div(np.mean(draws, axis=0), ocean)
    if deterministic:
        for k in ("r_overall", "energy_score", "crps_uv", "cov_uv_90", "spread_skill_ratio"):
            row[k] = np.nan
    else:
        row["r_overall"] = pcorr(vector_spread(draws, ocean, "abs")[ocean], emp_vec[ocean])
        row.update(SM.all_uncertainty_metrics(draws, true, ocean, levels=(0.9,)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--hetero_ckpt",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=100)
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--coupled_steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--n_emp", type=int, default=40)
    ap.add_argument("--near_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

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
    n_ocean = int(ocean.sum()); fields = ds.fields.cpu().numpy(); N = fields.shape[0]

    model = IC.StreamFunctionUNet(in_ch=2, base_ch=ca.get("base_ch", 64),
        time_dim=ca.get("time_dim", 256), cond_ch=cond_ch).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    diffusion = IC.DDPM(T=ca.get("T", 1000), beta_schedule=ca.get("schedule", "cosine"),
        device=device, noise_type=ca.get("noise_type", "div_free"),
        spectral_filter=ck.get("spectral_filter", None))
    het = load_hetero_magnitude_model(args.hetero_ckpt, device)
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")
    sargs = argparse.Namespace(pred_type=ck.get("pred_type"),
        inference_steps=args.coupled_steps, capture_every=10 ** 9, n_ensemble=args.n_draws)

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid),
                  size=min(args.n_frames, len(ds.valid)), replace=False))
    print(f"device={device}  frames={len(idxs)}  draws={args.n_draws}")

    rows = {"coupled_ff": [], "vcnn_centered": [], "vcnn": []}
    for fi, idx in enumerate(idxs):
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true = b["target"].cpu().numpy()
        pm = b["path_mask"]
        pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        src_f = int(ds.valid[idx]); pm_ocean = pm & ocean
        near, far = near_far_masks(pm, ocean, args.near_k)
        emp = empirical_neighbours(fields, true, pm_ocean, ocean, src_f, lags,
                                   args.n_emp, 48, 12, 1.0, n_ocean, N)
        emp_vec = vector_spread(emp, ocean, "abs")
        cond = project_prior_channels(b["cond"], n_obs, n_prior, ocean)

        _, _, members = IC.ensemble_infer(model, diffusion, cond, land, sargs, device, base_seed=idx)
        mu_n, sig_n = predict_speed_mean_sigma(het[0], het[1], het[2], land, data_std,
                                               device, cond, het[3])
        coupled = [helmholtz_project(x, ocean) for x in coupled_magnitude(members, mu_n, sig_n, ocean)]
        v_pred = vcnn.predict(true, pm, ocean)
        div_part = (v_pred.astype(np.float64)
                    - helmholtz_project(v_pred.astype(np.float64), ocean)).astype(np.float32)
        cff = [(x + div_part).astype(np.float32) for x in coupled]
        cff_mean = np.mean(cff, axis=0)
        # the hybrid: VCNN mean + our anomaly (ocean-masked)
        vc = [((v_pred + (c - cff_mean)) * ocean[None]).astype(np.float32) for c in cff]

        rows["coupled_ff"].append(panel(cff, true, ocean, near, far, data_std, emp_vec))
        rows["vcnn_centered"].append(panel(vc, true, ocean, near, far, data_std, emp_vec))
        rows["vcnn"].append(panel([v_pred], true, ocean, near, far, data_std, emp_vec, deterministic=True))
        if (fi + 1) % 20 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    import warnings; warnings.filterwarnings("ignore")
    keys = ["rmse_all_pct", "rmse_near_pct", "rmse_far_pct", "angle_all_deg",
            "mean_abs_div", "r_overall", "energy_score", "crps_uv", "cov_uv_90"]
    print(f"\n{'model':<15}" + "".join(f"{k.replace('_pct','%').replace('_deg','°').replace('_all','').replace('_uv',''):>13}" for k in keys))
    agg = {}
    for c in ("coupled_ff", "vcnn_centered", "vcnn"):
        agg[c] = {k: float(np.nanmean([r[k] for r in rows[c]])) for k in keys}
        print(f"{c:<15}" + "".join(f"{agg[c][k]:>13.3f}" for k in keys))

    # paired significance on energy score
    e_cff = np.array([r["energy_score"] for r in rows["coupled_ff"]])
    e_vc = np.array([r["energy_score"] for r in rows["vcnn_centered"]])
    d = e_vc - e_cff
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    winner = "vcnn_centered" if d.mean() < 0 else "coupled_ff"
    print(f"\nPAIRED energy score: vcnn_centered - coupled_ff = {d.mean():+.4f}  "
          f"(t={t:+.1f}, n={len(d)})  -> lower/better: {winner}"
          f"  [{'significant' if abs(t) > 2 else 'ns'}]")
    print(f"near-field RMSE: coupled_ff {agg['coupled_ff']['rmse_near_pct']:.0f}%  "
          f"vcnn_centered {agg['vcnn_centered']['rmse_near_pct']:.0f}%  vcnn {agg['vcnn']['rmse_near_pct']:.0f}%")


if __name__ == "__main__":
    main()
