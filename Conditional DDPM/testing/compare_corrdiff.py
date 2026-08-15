"""
Decisive head-to-head: fully-trained CorrDiff vs vcnn_centered vs coupled_ff.

CorrDiff ensemble = VCNN_prediction + {residuals sampled from the trained residual
diffusion}. vcnn_centered = VCNN + coupled-model anomaly (post-hoc proxy). coupled_ff
= the pure-generative model. Same frames/paths; full metric panel + paired energy test.

  python "Conditional DDPM/testing/compare_corrdiff.py" --n_frames 100
"""
import argparse, os, sys
import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.dirname(_here), os.path.join(_root, "Utils"),
           os.path.join(_root, "utils"), os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC
from select_full import project_prior_channels
from select_harness import accuracy_metrics, near_far_masks, empirical_neighbours, mean_abs_div
from baseline_adapters import VCNNAdapter
from _probe_calib_mag import pcorr, vector_spread, helmholtz_project
from _probe_calib_all import (load_hetero_magnitude_model, predict_speed_mean_sigma,
                              coupled_magnitude)
from model import UNet, StreamFunctionUNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from compare_hybrid import panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--hetero_ckpt",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff/corrdiff_last.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=100)
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--coupled_steps", type=int, default=50)
    ap.add_argument("--corrdiff_steps", type=int, default=50)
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
    ocean_t = torch.from_numpy(ocean); n_ocean = int(ocean.sum())
    fields = ds.fields.cpu().numpy(); N = fields.shape[0]

    # coupled diffusion (for vcnn_centered + coupled_ff)
    cmodel = IC.StreamFunctionUNet(in_ch=2, base_ch=ca.get("base_ch", 64),
        time_dim=ca.get("time_dim", 256), cond_ch=cond_ch).to(device)
    cmodel.load_state_dict(ck["model"]); cmodel.eval()
    diffusion = IC.DDPM(T=ca.get("T", 1000), beta_schedule=ca.get("schedule", "cosine"),
        device=device, noise_type=ca.get("noise_type", "div_free"),
        spectral_filter=ck.get("spectral_filter", None))
    het = load_hetero_magnitude_model(args.hetero_ckpt, device)
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")

    # CorrDiff residual model
    dk = torch.load(args.corrdiff_ckpt, map_location=device, weights_only=False)
    total_cond = dk["total_cond"]; da = dk.get("args", {})
    cdmodel = UNet(in_ch=2 + total_cond, base_ch=da.get("base_ch", 64),
                   time_dim=da.get("time_dim", 256), out_ch=2).to(device)
    cdmodel.load_state_dict(dk.get("ema", dk["model"])); cdmodel.eval()
    vdiff = VDiffusion(T=da.get("T", 1000), device=device)
    print(f"device={device}  corrdiff ep={dk.get('epoch')}  frames={args.n_frames}")

    sargs = argparse.Namespace(pred_type=ck.get("pred_type"),
        inference_steps=args.coupled_steps, capture_every=10 ** 9, n_ensemble=args.n_draws)
    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid),
                  size=min(args.n_frames, len(ds.valid)), replace=False))

    rows = {"corrdiff": [], "vcnn_centered": [], "coupled_ff": []}
    for fi, idx in enumerate(idxs):
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true = b["target"].cpu().numpy()
        pm = b["path_mask"]; pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        src_f = int(ds.valid[idx]); pm_ocean = pm & ocean
        near, far = near_far_masks(pm, ocean, args.near_k)
        emp = empirical_neighbours(fields, true, pm_ocean, ocean, src_f, lags,
                                   args.n_emp, 48, 12, 1.0, n_ocean, N)
        emp_vec = vector_spread(emp, ocean, "abs")

        # ---- coupled diffusion pass -> coupled_ff + vcnn_centered ----
        cond_c = project_prior_channels(b["cond"], n_obs, n_prior, ocean)
        _, _, members = IC.ensemble_infer(cmodel, diffusion, cond_c, land, sargs, device, base_seed=idx)
        mu_n, sig_n = predict_speed_mean_sigma(het[0], het[1], het[2], land, data_std, device, cond_c, het[3])
        coupled = [helmholtz_project(x, ocean) for x in coupled_magnitude(members, mu_n, sig_n, ocean)]
        v_pred = vcnn.predict(true, pm, ocean)
        div_part = (v_pred.astype(np.float64) - helmholtz_project(v_pred.astype(np.float64), ocean)).astype(np.float32)
        cff = [(x + div_part).astype(np.float32) for x in coupled]
        cff_mean = np.mean(cff, axis=0)
        vc = [((v_pred + (c - cff_mean)) * ocean[None]).astype(np.float32) for c in cff]

        # ---- CorrDiff: build its OWN cond layout (11-ch, as trained) + VCNN field ----
        ds.cond_ch = dk["cond_ch"]
        b_cd = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        ds.cond_ch = cond_ch                       # restore for next frame's coupled build
        cond_aug = torch.cat([b_cd["cond"], torch.from_numpy(v_pred)], dim=0).unsqueeze(0)
        res = ddim_sample_residual(cdmodel, cond_aug, ocean_t, vdiff, device,
                                   n_draws=args.n_draws, steps=args.corrdiff_steps, seed=idx).cpu().numpy()
        cd = [((v_pred + r) * ocean[None]).astype(np.float32) for r in res]

        rows["corrdiff"].append(panel(cd, true, ocean, near, far, data_std, emp_vec))
        rows["vcnn_centered"].append(panel(vc, true, ocean, near, far, data_std, emp_vec))
        rows["coupled_ff"].append(panel(cff, true, ocean, near, far, data_std, emp_vec))
        if (fi + 1) % 20 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    import warnings; warnings.filterwarnings("ignore")
    keys = ["rmse_all_pct", "rmse_near_pct", "rmse_far_pct", "angle_all_deg",
            "mean_abs_div", "r_overall", "energy_score", "crps_uv", "cov_uv_90"]
    print(f"\n{'model':<15}" + "".join(f"{k.replace('_pct','%').replace('_deg','°').replace('_all','').replace('_uv',''):>13}" for k in keys))
    agg = {}
    for c in ("corrdiff", "vcnn_centered", "coupled_ff"):
        agg[c] = {k: float(np.nanmean([r[k] for r in rows[c]])) for k in keys}
        print(f"{c:<15}" + "".join(f"{agg[c][k]:>13.3f}" for k in keys))

    ecd = np.array([r["energy_score"] for r in rows["corrdiff"]])
    evc = np.array([r["energy_score"] for r in rows["vcnn_centered"]])
    d = ecd - evc
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    win = "corrdiff" if d.mean() < 0 else "vcnn_centered"
    print(f"\nPAIRED energy: corrdiff - vcnn_centered = {d.mean():+.4f} (t={t:+.1f}, n={len(d)}) "
          f"-> better: {win}  [{'significant' if abs(t) > 2 else 'ns'}]")


if __name__ == "__main__":
    main()
