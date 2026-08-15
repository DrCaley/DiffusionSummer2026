"""
Head-to-head: the SINGLE EDM stream-function model vs the 5-part `coupled` pipeline,
on identical frames with the identical metric panel. Answers the real question the
go/no-go could not: is the single model actually COMPETITIVE (accuracy, direction,
calibration), not merely non-collapsing?

Both candidates see the same frame, same robot path (seed=idx), same empirical
neighbour set. Coupled gets its 10-ch legacy conditioning; EDM gets its 11-ch
conditioning (dist-to-path) — each the layout it was trained on.

  .venv/bin/python "Conditional DDPM/testing/compare_edm_coupled.py" \
      --n_frames 20 --n_draws 20 --edm_steps 32 --coupled_steps 50
"""
import argparse, os, sys, time
import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.dirname(_here), os.path.join(_root, "Utils"),
           os.path.join(_root, "utils"), os.path.join(_root, "Eddies"),
           os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC
import selection_metrics as SM
import train_edm as EDM
from select_harness import (accuracy_metrics, mean_abs_div, eddy_score,
                            empirical_neighbours, near_far_masks)
from _probe_calib_mag import (pcorr, directional_spread, magnitude_spread,
                             vector_spread, helmholtz_project, EPS)
from _probe_calib_all import (load_hetero_magnitude_model, predict_speed_mean_sigma,
                             coupled_magnitude)
from model import StreamFunctionUNet


def panel(draws, ang_mod, true, ocean, near, far, data_std, land,
          ang_emp, mag_emp, all_emp):
    row = {}
    row.update(accuracy_metrics(draws, true, ocean, near, far, data_std))
    row["mean_abs_div"] = mean_abs_div(np.mean(draws, axis=0), ocean)
    row["r_angle"] = pcorr(ang_emp[ocean], ang_mod[ocean])
    row["r_mag"] = pcorr(mag_emp[ocean], magnitude_spread(draws, ocean, "abs")[ocean])
    row["r_overall"] = pcorr(all_emp[ocean], vector_spread(draws, ocean, "abs")[ocean])
    row.update(SM.all_uncertainty_metrics(draws, true, ocean))
    row.update(eddy_score(np.mean(draws, axis=0), true, land))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--hetero_ckpt",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--edm_ckpt", default="Models/edm/edm_last.pt")
    ap.add_argument("--pickle", default="Datasets/pickles/data_divfree_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=20)
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--edm_steps", type=int, default=32)
    ap.add_argument("--coupled_steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--n_emp", type=int, default=40)
    ap.add_argument("--guard", type=int, default=48)
    ap.add_argument("--min_sep", type=int, default=12)
    ap.add_argument("--prior_weight", type=float, default=1.0)
    ap.add_argument("--near_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="Conditional DDPM/results/edm_vs_coupled")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")

    # ---- coupled model (10-ch cond) ----
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    pred_type = ck.get("pred_type"); ca = ck.get("args", {})
    lags = tuple(ck.get("lags", (13, 25))); cond_ch_c = ck.get("cond_ch", 10)
    data_std = float(ck.get("data_std") or 1.0)
    ds = IC.ConditionalOceanDataset(
        args.pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    land_np = ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land_np
    n_ocean = max(int(ocean_np.sum()), 1); fields = ds.fields.cpu().numpy(); N = fields.shape[0]
    coupled = IC.StreamFunctionUNet(in_ch=2, base_ch=ca.get("base_ch", 64),
        time_dim=ca.get("time_dim", 256), cond_ch=cond_ch_c).to(device)
    coupled.load_state_dict(ck["model"]); coupled.eval()
    diffusion = IC.DDPM(T=ca.get("T", 1000), beta_schedule=ca.get("schedule", "cosine"),
        device=device, noise_type=ca.get("noise_type", "div_free"),
        spectral_filter=ck.get("spectral_filter", None))
    het_net, hsm, hss, het_clip = load_hetero_magnitude_model(args.hetero_ckpt, device)

    # ---- EDM model (11-ch cond) ----
    ek = torch.load(args.edm_ckpt, map_location=device, weights_only=False)
    ea = ek.get("args", {}); cond_ch_e = ek["cond_ch"]; sigma_data = float(ek["sigma_data"])
    edm = StreamFunctionUNet(in_ch=2, base_ch=ea.get("base_ch", 64),
        time_dim=ea.get("time_dim", 256), cond_ch=cond_ch_e).to(device)
    edm.load_state_dict(ek.get("ema", ek["model"])); edm.eval()
    edm_noise_fn = EDM.make_noise_fn(spectral_filter=None)   # div-free (v2)
    ocean_t = torch.from_numpy(ocean_np)
    print(f"device={device}  coupled cond_ch={cond_ch_c}  edm cond_ch={cond_ch_e} "
          f"sigma_data={sigma_data} edm_ep={ek.get('epoch')}")

    sargs = argparse.Namespace(pred_type=pred_type, inference_steps=args.coupled_steps,
        capture_every=10 ** 9, n_ensemble=args.n_draws)

    rng0 = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng0.choice(len(ds.valid),
                  size=min(args.n_frames, len(ds.valid)), replace=False))
    rows = {"coupled": [], "edm": []}
    t_edm = t_cpl = 0.0

    for fi, idx in enumerate(idxs):
        # ---- shared frame quantities (via coupled 10-ch build; truth/path seed=idx) ----
        ds.cond_ch = cond_ch_c
        b_c = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true_np = b_c["target"].cpu().numpy()
        pm = b_c["path_mask"]; pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        pm_ocean = pm & ocean_np; src_f = int(ds.valid[idx])
        near, far = near_far_masks(pm, ocean_np, args.near_k)
        empirical = empirical_neighbours(fields, true_np, pm_ocean, ocean_np, src_f,
            lags, args.n_emp, args.guard, args.min_sep, args.prior_weight, n_ocean, N)
        ang_emp = directional_spread(empirical, ocean_np)
        mag_emp = magnitude_spread(empirical, ocean_np, "abs")
        all_emp = vector_spread(empirical, ocean_np, "abs")

        # ---- coupled ----
        t0 = time.time()
        _, _, members = IC.ensemble_infer(coupled, diffusion, b_c["cond"], land_np,
                                          sargs, device, base_seed=idx)
        mu_n, sig_n = predict_speed_mean_sigma(het_net, hsm, hss, land_np, data_std,
                                               device, b_c["cond"], het_clip)
        draws_c = coupled_magnitude(members, mu_n, sig_n, ocean_np)
        draws_c = [helmholtz_project(d, ocean_np) for d in draws_c]
        t_cpl += time.time() - t0
        rows["coupled"].append(panel(draws_c, directional_spread(members, ocean_np),
            true_np, ocean_np, near, far, data_std, land_np, ang_emp, mag_emp, all_emp))

        # ---- EDM (11-ch cond, same frame/path) ----
        ds.cond_ch = cond_ch_e
        b_e = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        t0 = time.time()
        edm_t = EDM.edm_sample(edm, b_e["cond"].unsqueeze(0), ocean_t, sigma_data,
                               device, edm_noise_fn, n_draws=args.n_draws,
                               steps=args.edm_steps, seed=idx)
        draws_e = [edm_t[k].cpu().numpy().astype(np.float32) for k in range(args.n_draws)]
        t_edm += time.time() - t0
        rows["edm"].append(panel(draws_e, directional_spread(draws_e, ocean_np),
            true_np, ocean_np, near, far, data_std, land_np, ang_emp, mag_emp, all_emp))
        print(f"[{fi+1}/{len(idxs)}] frame {src_f}")

    # ---- aggregate + print ----
    keys = list(rows["coupled"][0].keys())
    import warnings; warnings.filterwarnings("ignore")
    agg = {c: {k: float(np.nanmean([r[k] for r in rows[c]])) for k in keys}
           for c in ("coupled", "edm")}
    head = ["rmse_all_pct", "rmse_near_pct", "rmse_far_pct", "angle_all_deg",
            "angle_near_deg", "r_angle", "r_mag", "r_overall", "spread_error_corr",
            "cov_uv_90", "crps_uv", "energy_score", "spread_skill_ratio", "mean_abs_div"]
    print(f"\n{'metric':>20} | {'coupled':>10} | {'edm(single)':>12} | winner")
    print("-" * 62)
    lower_better = {"rmse_all_pct", "rmse_near_pct", "rmse_far_pct", "angle_all_deg",
                    "angle_near_deg", "crps_uv", "energy_score", "mean_abs_div"}
    for k in head:
        cv, ev = agg["coupled"][k], agg["edm"][k]
        if k == "cov_uv_90":
            win = "edm" if abs(ev - 0.9) < abs(cv - 0.9) else "coupled"
        elif k == "spread_skill_ratio":
            win = "edm" if abs(ev - 1.0) < abs(cv - 1.0) else "coupled"
        elif k in lower_better:
            win = "edm" if ev < cv else "coupled"
        else:
            win = "edm" if ev > cv else "coupled"
        print(f"{k:>20} | {cv:>10.3f} | {ev:>12.3f} | {win}")
    print(f"\ntiming: coupled {t_cpl/len(idxs):.1f}s/frame  edm {t_edm/len(idxs):.1f}s/frame")
    print(f"(cov@90 target 0.90; spread_skill target 1.0; div/crps/energy/rmse/angle lower=better)")


if __name__ == "__main__":
    main()
