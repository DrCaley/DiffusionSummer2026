"""
Does v3's class-leading spread calibration make a better hybrid?

v3 (analog-trained) alone has bad near-path accuracy but the best-calibrated spread we have
(r_angle ~0.81, cov@90 ~0.79). So test the hybrid trick with v3 as the ANOMALY source:

    hybrid_v3 = corrdiff_dist ensemble mean (accurate)  +  (v3 draw - v3 ensemble mean)

Both corrdiff_dist and v3 are VCNN-anchored residual models (mean_type=vcnn, use_dist=1),
so they share the exact conditioning stack [cond | VCNN | dist] and are sampled identically;
only the network weights differ. Scores corrdiff_dist, v3, and hybrid_v3 on identical
frames. Truth-based metrics + analog r_* (secondary) + rank histogram.

  python "Conditional DDPM/testing/compare_hybridv3.py" --n_frames 120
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
from train_corrdiff_v2 import dist_channel


def _load_resid(ckpt, device):
    """Load a VCNN-anchored residual model (corrdiff_dist / v3). Returns (net, use_dist)."""
    d = torch.load(ckpt, map_location=device, weights_only=False)
    assert d.get("mean_type", "vcnn") == "vcnn", f"{ckpt} is not VCNN-anchored"
    a = d.get("args", {})
    net = UNet(in_ch=2 + d["total_cond"], base_ch=a.get("base_ch", 64),
               time_dim=a.get("time_dim", 256), out_ch=2).to(device)
    net.load_state_dict(d.get("ema", d["model"])); net.eval()
    return net, d.get("use_dist", False), d["cond_ch"], d.get("epoch")


def _load_direct(ckpt, device):
    """Load the anchor-free direct model (x0=truth, cond-concat only). Returns (net, cond_ch)."""
    d = torch.load(ckpt, map_location=device, weights_only=False)
    assert d.get("kind") == "direct", f"{ckpt} is not a direct (anchor-free) model"
    a = d.get("args", {})
    net = UNet(in_ch=2 + d["cond_ch"], base_ch=a.get("base_ch", 64),
               time_dim=a.get("time_dim", 256), out_ch=2).to(device)
    net.load_state_dict(d.get("ema", d["model"])); net.eval()
    return net, d["cond_ch"], d.get("epoch")


def score(draws, true, ocean, near, far, data_std, emp_maps):
    ang_emp, mag_emp, all_emp = emp_maps
    am = accuracy_metrics(draws, true, ocean, near, far, data_std)
    um = SM.all_uncertainty_metrics(draws, true, ocean, levels=(0.9,))
    return dict(rmse_ms=float(np.sqrt(am["mse_m2"])), rmse_near_pct=am["rmse_near_pct"],
                angle=am["angle_all_deg"], cov90=um["cov_uv_90"], energy=um["energy_score"],
                crps=um["crps_uv"], rank_outlier=um["rank_outlier"],
                r_overall=pcorr(all_emp[ocean], vector_spread(draws, ocean, "abs")[ocean]),
                r_angle=pcorr(ang_emp[ocean], directional_spread(draws, ocean)[ocean]),
                r_mag=pcorr(mag_emp[ocean], magnitude_spread(draws, ocean, "abs")[ocean]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--mean_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")   # accurate mean
    ap.add_argument("--anom_ckpt", default="Models/corrdiff_v3/corrdiff_v3_last.pt")      # v3 anomalies
    ap.add_argument("--direct_ckpt", default="Models/direct/direct_last.pt")              # reigning-hybrid anomalies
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

    net_m, dist_m, cch_m, ep_m = _load_resid(args.mean_ckpt, device)
    net_a, dist_a, cch_a, ep_a = _load_resid(args.anom_ckpt, device)
    net_d, cch_d, ep_d = _load_direct(args.direct_ckpt, device)
    assert cch_m == cch_a == cch_d, "mean/anomaly/direct cond layouts differ"
    cond_ch = cch_m
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")
    print(f"device={device}  mean_ep={ep_m} v3_ep={ep_a} direct_ep={ep_d}  n={args.n_frames}x{args.n_draws}")

    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cond_ch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    ocean_t = torch.from_numpy(ocean); n_ocean = int(ocean.sum())
    fields = ds.fields.cpu().numpy(); N = fields.shape[0]

    def draws_of(net, use_dist, b, v_pred, pm, idx):
        parts = [b["cond"], torch.from_numpy(v_pred)]
        if use_dist:
            parts.append(torch.from_numpy(dist_channel(pm)[None]))
        r = ddim_sample_residual(net, torch.cat(parts, dim=0).unsqueeze(0), ocean_t, diff,
                                 device, args.n_draws, args.steps, seed=idx)
        return [((v_pred + rr.cpu().numpy()) * ocean[None]).astype(np.float32) for rr in r]

    def draws_direct(net, b, idx):
        """Anchor-free: cond only; draws ARE fields."""
        r = ddim_sample_residual(net, b["cond"].unsqueeze(0), ocean_t, diff,
                                 device, args.n_draws, args.steps, seed=idx)
        return [(rr.cpu().numpy() * ocean[None]).astype(np.float32) for rr in r]

    def err_std(draws, true):
        """Per-component |error| and ensemble std over ocean pixels (standardized units)."""
        arr = np.stack(draws, 0)                       # (D,2,H,W)
        err = true - arr.mean(0); std = arr.std(0)
        return (np.abs(err)[:, ocean].ravel().astype(np.float32),
                std[:, ocean].ravel().astype(np.float32))

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid), size=min(args.n_frames, len(ds.valid)), replace=False))
    cfgs = ["corrdiff_dist", "direct", "v3", "hybrid_direct", "hybrid_v3"]
    rows = {c: [] for c in cfgs}
    calib_cfgs = ["corrdiff_dist", "hybrid_direct", "hybrid_v3"]
    calib_acc = {c: [] for c in calib_cfgs}            # per-frame (|err|, std) for matched-cov sharpness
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
        d_m = draws_of(net_m, dist_m, b, v_pred, pm, idx)      # corrdiff_dist (accurate mean)
        d_a = draws_of(net_a, dist_a, b, v_pred, pm, idx)      # v3 (calibrated anomalies)
        d_dir = draws_direct(net_d, b, idx)                    # direct (reigning-hybrid anomalies)
        m_mean = np.mean(d_m, axis=0)
        a_mean = np.mean(d_a, axis=0); dir_mean = np.mean(d_dir, axis=0)
        d_hv3 = [((m_mean + (d - a_mean)) * ocean[None]).astype(np.float32) for d in d_a]
        d_hdir = [((m_mean + (d - dir_mean)) * ocean[None]).astype(np.float32) for d in d_dir]
        packs = {"corrdiff_dist": d_m, "direct": d_dir, "v3": d_a,
                 "hybrid_direct": d_hdir, "hybrid_v3": d_hv3}
        for c in cfgs:
            rows[c].append(score(packs[c], true, ocean, near, far, data_std, emp_maps))
        for c in calib_cfgs:
            calib_acc[c].append(err_std(packs[c], true))
        if (fi + 1) % 20 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    keys = ["rmse_ms", "rmse_near_pct", "angle", "energy", "crps", "rank_outlier",
            "r_overall", "r_angle", "r_mag", "cov90"]
    print(f"\n{'config':<15}" + "".join(f"{k:>11}" for k in keys))
    for c in cfgs:
        print(f"{c:<15}" + "".join(f"{np.nanmean([r[k] for r in rows[c]]):>11.4f}" for k in keys))

    def paired(a, b, k):
        x = np.array([r[k] for r in rows[a]]); y = np.array([r[k] for r in rows[b]])
        m = np.isfinite(x) & np.isfinite(y); d = y[m] - x[m]
        return d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)
    print("\n=== hybrid_v3 vs corrdiff_dist (want: ~0 rmse/energy, + r_angle/cov90) ===")
    for k in ["rmse_ms", "energy", "r_angle", "r_overall", "cov90"]:
        dm, t = paired("corrdiff_dist", "hybrid_v3", k)
        print(f"  {k:<12} Δ={dm:+.4f}  t={t:+.1f}")
    print("\n=== DECISIVE: hybrid_v3 vs hybrid_direct (reigning champion, same mean) ===")
    for k in ["rmse_ms", "energy", "crps", "r_overall", "r_angle", "cov90", "rank_outlier"]:
        dm, t = paired("hybrid_direct", "hybrid_v3", k)
        print(f"  {k:<12} Δ={dm:+.4f}  t={t:+.1f}")

    # --- Sharpness subject to calibration (Gneiting): inflate each spread by a scalar to
    # nominal 90% central coverage (2-fold cross-fit by frame parity), then compare the
    # calibrated interval WIDTH. Same mean => same errors => the sharper-when-calibrated
    # ensemble is the one whose spread PATTERN better tracks the true errors. Width in m/s.
    Z = 1.6449
    def matched(cfg):
        acc = calib_acc[cfg]; covs, widths, lams = [], [], []
        for tp in (0, 1):
            cal = [acc[i] for i in range(len(acc)) if i % 2 != tp]
            tst = [acc[i] for i in range(len(acc)) if i % 2 == tp]
            if not cal or not tst:
                continue
            ae_c = np.concatenate([a for a, _ in cal]); sd_c = np.concatenate([s for _, s in cal])
            lam = float(np.quantile(ae_c / (sd_c + 1e-8), 0.90) / Z)      # hit 90% cov on cal
            ae_t = np.concatenate([a for a, _ in tst]); sd_t = np.concatenate([s for _, s in tst])
            covs.append(float(np.mean(ae_t <= Z * lam * sd_t)))
            widths.append(float(np.mean(2 * Z * lam * sd_t) * data_std))  # physical m/s
            lams.append(lam)
        return np.mean(covs), np.mean(widths), np.mean(lams)
    print("\n=== SHARPNESS @ MATCHED 90% COVERAGE (2-fold; lower width = better) ===")
    print(f"  {'config':<15}{'test_cov':>10}{'width_m/s':>12}{'inflation_λ':>13}")
    mw = {}
    for c in calib_cfgs:
        cov, w, lam = matched(c); mw[c] = w
        print(f"  {c:<15}{cov:>10.3f}{w:>12.4f}{lam:>13.2f}")
    if "hybrid_direct" in mw and "hybrid_v3" in mw:
        win = "hybrid_v3" if mw["hybrid_v3"] < mw["hybrid_direct"] else "hybrid_direct"
        print(f"  --> at matched coverage, SHARPER = {win} "
              f"(v3/direct width ratio = {mw['hybrid_v3']/mw['hybrid_direct']:.3f})")

    out = os.path.join(_root, "Conditional DDPM", "results", f"compare_hybridv3_s{args.seed}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"rows": rows, "config": vars(args)}, out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
