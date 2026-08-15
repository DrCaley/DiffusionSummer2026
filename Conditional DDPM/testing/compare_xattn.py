"""
Cross-attention head-to-head. Evaluates, on IDENTICAL frames/paths/draws/empirical reference:
  corrdiff, direct (concat anchor-free), xattn (cross-attn anchor-free),
  hybrid       = CorrDiff mean + direct anomalies   (our current best),
  hybrid_xattn = CorrDiff mean + xattn anomalies.

Answers: (a) does cross-attention beat channel-concat as an anchor-free model (xattn vs
direct)? (b) does xattn's spread make an even better hybrid (hybrid_xattn vs hybrid)? RMSE m/s,
paired t per metric.

  python "Conditional DDPM/testing/compare_xattn.py" --n_frames 120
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
from xattn_model import XAttnUNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_corrdiff_v2 import dist_channel
from train_xattn import ddim_sample_xattn


def score(draws, true, ocean, near, far, data_std, emp_maps):
    ang_emp, mag_emp, all_emp = emp_maps
    am = accuracy_metrics(draws, true, ocean, near, far, data_std)
    um = SM.all_uncertainty_metrics(draws, true, ocean, levels=(0.9,))
    return dict(rmse_ms=float(np.sqrt(am["mse_m2"])), rmse_near_pct=am["rmse_near_pct"],
                angle=am["angle_all_deg"], cov90=um["cov_uv_90"], energy=um["energy_score"],
                crps=um["crps_uv"], rank_ri=um["rank_ri"], rank_outlier=um["rank_outlier"],
                r_overall=pcorr(all_emp[ocean], vector_spread(draws, ocean, "abs")[ocean]),
                r_angle=pcorr(ang_emp[ocean], directional_spread(draws, ocean)[ocean]),
                r_mag=pcorr(mag_emp[ocean], magnitude_spread(draws, ocean, "abs")[ocean]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--direct_ckpt", default="Models/direct/direct_last.pt")
    ap.add_argument("--xattn_ckpt", default="Models/xattn/xattn_last.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=120)
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--n_emp", type=int, default=40)
    ap.add_argument("--near_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    lags = tuple(ck.get("lags", (13, 25))); data_std = float(ck.get("data_std") or 1.0)
    diff = VDiffusion(T=1000, device=device)

    dc = torch.load(args.corrdiff_ckpt, map_location=device, weights_only=False)
    cond_ch = dc["cond_ch"]; use_dist = dc.get("use_dist", False); ac = dc.get("args", {})
    assert dc.get("mean_type", "vcnn") == "vcnn", "expects a VCNN-anchored corrdiff ckpt"
    net_cd = UNet(in_ch=2 + dc["total_cond"], base_ch=ac.get("base_ch", 64),
                  time_dim=ac.get("time_dim", 256), out_ch=2).to(device)
    net_cd.load_state_dict(dc.get("ema", dc["model"])); net_cd.eval()
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")

    dd = torch.load(args.direct_ckpt, map_location=device, weights_only=False)
    ad = dd.get("args", {})
    net_dir = UNet(in_ch=2 + dd["cond_ch"], base_ch=ad.get("base_ch", 64),
                   time_dim=ad.get("time_dim", 256), out_ch=2).to(device)
    net_dir.load_state_dict(dd.get("ema", dd["model"])); net_dir.eval()

    dx = torch.load(args.xattn_ckpt, map_location=device, weights_only=False)
    ax = dx.get("args", {})
    net_xa = XAttnUNet(in_ch=2, cond_ch=dx["cond_ch"], base_ch=ax.get("base_ch", 64),
                       time_dim=ax.get("time_dim", 256), out_ch=2,
                       cond_dim=ax.get("cond_dim", 256), heads=ax.get("heads", 4)).to(device)
    net_xa.load_state_dict(dx.get("ema", dx["model"])); net_xa.eval()
    assert dd["cond_ch"] == cond_ch == dx["cond_ch"], "cond layouts differ"
    print(f"device={device}  corrdiff_ep={dc.get('epoch')} direct_ep={dd.get('epoch')} "
          f"xattn_ep={dx.get('epoch')}  n={args.n_frames}x{args.n_draws}")

    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cond_ch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    ocean_t = torch.from_numpy(ocean); n_ocean = int(ocean.sum())
    fields = ds.fields.cpu().numpy(); N = fields.shape[0]

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid), size=min(args.n_frames, len(ds.valid)), replace=False))
    cfgs = ["corrdiff", "direct", "xattn", "hybrid", "hybrid_xattn"]
    rows = {c: [] for c in cfgs}
    for fi, idx in enumerate(idxs):
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true = b["target"].cpu().numpy()
        pm = b["path_mask"]; pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        src_f = int(ds.valid[idx]); pm_ocean = pm & ocean
        near, far = near_far_masks(pm, ocean, args.near_k)
        emp = empirical_neighbours(fields, true, pm_ocean, ocean, src_f, lags, args.n_emp, 48, 12, 1.0, n_ocean, N)
        emp_maps = (directional_spread(emp, ocean), magnitude_spread(emp, ocean, "abs"),
                    vector_spread(emp, ocean, "abs"))

        v_pred = vcnn.predict(true, pm, ocean)
        parts = [b["cond"], torch.from_numpy(v_pred)]
        if use_dist:
            parts.append(torch.from_numpy(dist_channel(pm)[None]))
        r_cd = ddim_sample_residual(net_cd, torch.cat(parts, dim=0).unsqueeze(0), ocean_t, diff, device, args.n_draws, args.steps, seed=idx)
        draws_cd = [((v_pred + r.cpu().numpy()) * ocean[None]).astype(np.float32) for r in r_cd]
        r_dir = ddim_sample_residual(net_dir, b["cond"].unsqueeze(0), ocean_t, diff, device, args.n_draws, args.steps, seed=idx)
        draws_dir = [(r.cpu().numpy() * ocean[None]).astype(np.float32) for r in r_dir]
        r_xa = ddim_sample_xattn(net_xa, b["cond"].unsqueeze(0), ocean_t, diff, device, args.n_draws, args.steps, seed=idx)
        draws_xa = [(r.cpu().numpy() * ocean[None]).astype(np.float32) for r in r_xa]

        cd_mean = np.mean(draws_cd, 0); dir_mean = np.mean(draws_dir, 0); xa_mean = np.mean(draws_xa, 0)
        hyb = [((cd_mean + (d - dir_mean)) * ocean[None]).astype(np.float32) for d in draws_dir]
        hyb_xa = [((cd_mean + (d - xa_mean)) * ocean[None]).astype(np.float32) for d in draws_xa]
        packs = {"corrdiff": draws_cd, "direct": draws_dir, "xattn": draws_xa,
                 "hybrid": hyb, "hybrid_xattn": hyb_xa}
        for c in cfgs:
            rows[c].append(score(packs[c], true, ocean, near, far, data_std, emp_maps))
        if (fi + 1) % 20 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    keys = ["rmse_ms", "rmse_near_pct", "angle", "energy", "crps", "rank_ri", "rank_outlier",
            "r_overall", "r_angle", "r_mag", "cov90"]
    print(f"\n{'config':<14}" + "".join(f"{k:>11}" for k in keys))
    for c in cfgs:
        print(f"{c:<14}" + "".join(f"{np.nanmean([r[k] for r in rows[c]]):>11.4f}" for k in keys))

    def paired(a, b, k):
        x = np.array([r[k] for r in rows[a]]); y = np.array([r[k] for r in rows[b]])
        m = np.isfinite(x) & np.isfinite(y); d = y[m] - x[m]
        return d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)
    print("\n=== key contrasts ===")
    for (a, b, label) in [("direct", "xattn", "xattn vs direct (cross-attn vs concat)"),
                          ("hybrid", "hybrid_xattn", "hybrid_xattn vs hybrid (does xattn spread help our best)")]:
        print(f"  {label}:")
        for k in ["rmse_ms", "energy", "r_angle", "r_overall"]:
            dm, t = paired(a, b, k)
            print(f"    {k:<11} Δ={dm:+.4f}  t={t:+.1f}")
    out_pt = os.path.join(_root, "Conditional DDPM", "results", f"compare_xattn_s{args.seed}.pt")
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save({"rows": rows, "config": vars(args)}, out_pt)
    print(f"\nwrote {out_pt}")


if __name__ == "__main__":
    main()
