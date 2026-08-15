"""
Head-to-head: original CorrDiff (v1 = VCNN mean + residual) vs CorrDiff v2 (prior-aware
mean + noise-augmented residual + distance-to-observation channel). Same frames / paths /
draws; clean observations; clean empirical spread reference. RMSE reported in m/s.

  python "Conditional DDPM/testing/compare_v2.py" --n_frames 60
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
import selection_metrics as SM
from select_harness import accuracy_metrics, near_far_masks, empirical_neighbours
from _probe_calib_mag import pcorr, directional_spread, magnitude_spread, vector_spread
from baseline_adapters import VCNNAdapter
from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_corrdiff_v2 import PriorMean, dist_channel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff/corrdiff_last.pt")        # v1
    ap.add_argument("--corrdiff_v2_ckpt", default="Models/corrdiff_v2/corrdiff_v2_last.pt")
    ap.add_argument("--prior_mean_ckpt", default="Models/prior_mean/prior_mean_last.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=60)
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--n_emp", type=int, default=40)
    ap.add_argument("--guard", type=int, default=48)
    ap.add_argument("--min_sep", type=int, default=12)
    ap.add_argument("--prior_weight", type=float, default=1.0)
    ap.add_argument("--near_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    lags = tuple(ck.get("lags", (13, 25))); data_std = float(ck.get("data_std") or 1.0)
    diff = VDiffusion(T=1000, device=device)

    # v1 (VCNN mean)
    d1 = torch.load(args.corrdiff_ckpt, map_location=device, weights_only=False)
    cond_ch = d1["cond_ch"]; tot1 = d1["total_cond"]; a1 = d1.get("args", {})
    net1 = UNet(in_ch=2 + tot1, base_ch=a1.get("base_ch", 64),
                time_dim=a1.get("time_dim", 256), out_ch=2).to(device)
    net1.load_state_dict(d1.get("ema", d1["model"])); net1.eval()
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")

    # v2 (prior mean + dist)
    d2 = torch.load(args.corrdiff_v2_ckpt, map_location=device, weights_only=False)
    tot2 = d2["total_cond"]; use_dist = d2["use_dist"]; a2 = d2.get("args", {})  # hard reads:
    # v2/v3 ckpts always save these; silent defaults could mis-anchor (audit fix)
    net2 = UNet(in_ch=2 + tot2, base_ch=a2.get("base_ch", 64),
                time_dim=a2.get("time_dim", 256), out_ch=2).to(device)
    net2.load_state_dict(d2.get("ema", d2["model"])); net2.eval()
    mean_type2 = d2["mean_type"]
    prior = PriorMean(args.prior_mean_ckpt, device) if mean_type2 == "prior" else None
    print(f"device={device}  v1_ep={d1.get('epoch')}  v2_ep={d2.get('epoch')}  "
          f"tot1={tot1} tot2={tot2} use_dist={use_dist}")

    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cond_ch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    ocean_t = torch.from_numpy(ocean); n_ocean = int(ocean.sum())
    ocean_dev = ocean_t.to(device).float()[None, None]
    fields_raw = ds.fields.cpu().numpy(); N = fields_raw.shape[0]

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid),
                  size=min(args.n_frames, len(ds.valid)), replace=False))
    rows = {"v1": [], "v2": []}
    for fi, idx in enumerate(idxs):
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true = b["target"].cpu().numpy()
        pm = b["path_mask"]; pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        src_f = int(ds.valid[idx]); pm_ocean = pm & ocean
        near, far = near_far_masks(pm, ocean, args.near_k)
        emp = empirical_neighbours(fields_raw, true, pm_ocean, ocean, src_f, lags,
                                   args.n_emp, args.guard, args.min_sep, args.prior_weight, n_ocean, N)
        ang_emp = directional_spread(emp, ocean); mag_emp = magnitude_spread(emp, ocean, "abs")
        all_emp = vector_spread(emp, ocean, "abs")

        v_pred = vcnn.predict(true, pm, ocean)
        ca1 = torch.cat([b["cond"], torch.from_numpy(v_pred)], dim=0).unsqueeze(0)
        r1 = ddim_sample_residual(net1, ca1, ocean_t, diff, device, args.n_draws, args.steps, seed=idx)
        draws1 = [((v_pred + r.cpu().numpy()) * ocean[None]).astype(np.float32) for r in r1]

        mean2 = v_pred if mean_type2 == "vcnn" else prior.predict_batch(b["cond"].unsqueeze(0), ocean_dev)[0]
        parts = [b["cond"], torch.from_numpy(mean2)]
        if use_dist:
            parts.append(torch.from_numpy(dist_channel(pm)[None]))
        ca2 = torch.cat(parts, dim=0).unsqueeze(0)
        r2 = ddim_sample_residual(net2, ca2, ocean_t, diff, device, args.n_draws, args.steps, seed=idx)
        draws2 = [((mean2 + r.cpu().numpy()) * ocean[None]).astype(np.float32) for r in r2]

        for tag, draws in (("v1", draws1), ("v2", draws2)):
            am = accuracy_metrics(draws, true, ocean, near, far, data_std)
            um = SM.all_uncertainty_metrics(draws, true, ocean, levels=(0.9,))
            rows[tag].append(dict(
                rmse_ms=float(np.sqrt(am["mse_m2"])), rmse_near_pct=am["rmse_near_pct"],
                angle=am["angle_all_deg"], cov90=um["cov_uv_90"], energy=um["energy_score"],
                crps=um["crps_uv"],
                r_overall=pcorr(all_emp[ocean], vector_spread(draws, ocean, "abs")[ocean]),
                r_angle=pcorr(ang_emp[ocean], directional_spread(draws, ocean)[ocean]),
                r_mag=pcorr(mag_emp[ocean], magnitude_spread(draws, ocean, "abs")[ocean])))
        if (fi + 1) % 20 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    keys = ["rmse_ms", "rmse_near_pct", "angle", "r_overall", "r_angle", "r_mag",
            "cov90", "energy", "crps"]
    print(f"\n{'metric':<14}{'v1 (VCNN)':>12}{'v2 (prior+aug)':>16}{'delta':>10}")
    for k in keys:
        m1 = float(np.nanmean([r[k] for r in rows['v1']]))
        m2 = float(np.nanmean([r[k] for r in rows['v2']]))
        print(f"{k:<14}{m1:>12.4f}{m2:>16.4f}{m2-m1:>+10.4f}")
    # paired energy significance
    e1 = np.array([r["energy"] for r in rows["v1"]]); e2 = np.array([r["energy"] for r in rows["v2"]])
    d = e2 - e1; t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)
    print(f"\nPAIRED energy v2-v1 = {d.mean():+.4f} (t={t:+.1f}, n={len(d)}) "
          f"-> {'v2 better' if d.mean()<0 else 'v1 better'} [{'sig' if abs(t)>2 else 'ns'}]")


if __name__ == "__main__":
    main()
