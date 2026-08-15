"""
Definitive PARADIGM comparison — settles which approach is better for our problem:

  CorrDiff : VCNN-anchored residual + distance channel   (our best; anchored)
  direct   : anchor-free full-field conditional diffusion (the comparison paradigm)

IDENTICAL frames / paths / draws / empirical-spread reference / metrics. RMSE in m/s.
Both models share the same VDiffusion core and see the same observations+priors+geometry;
the ONLY difference is the paradigm (anchored residual vs anchor-free field). Reports the
full panel + paired energy significance so the winner is unambiguous.

  python "Conditional DDPM/testing/compare_direct.py" --n_frames 100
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")  # our best
    ap.add_argument("--direct_ckpt", default="Models/direct/direct_last.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=100)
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

    # CorrDiff (VCNN mean + residual + dist)
    dc = torch.load(args.corrdiff_ckpt, map_location=device, weights_only=False)
    cond_ch = dc["cond_ch"]; use_dist = dc.get("use_dist", False)
    assert dc.get("mean_type", "vcnn") == "vcnn", "compare_direct expects the VCNN-anchored CorrDiff"
    ac = dc.get("args", {})
    net_cd = UNet(in_ch=2 + dc["total_cond"], base_ch=ac.get("base_ch", 64),
                  time_dim=ac.get("time_dim", 256), out_ch=2).to(device)
    net_cd.load_state_dict(dc.get("ema", dc["model"])); net_cd.eval()
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")

    # direct (anchor-free field)
    dd = torch.load(args.direct_ckpt, map_location=device, weights_only=False)
    assert dd.get("cond_ch") == cond_ch, "cond layouts differ — not a fair comparison"
    ad = dd.get("args", {})
    net_dir = UNet(in_ch=2 + dd["cond_ch"], base_ch=ad.get("base_ch", 64),
                   time_dim=ad.get("time_dim", 256), out_ch=2).to(device)
    net_dir.load_state_dict(dd.get("ema", dd["model"])); net_dir.eval()
    print(f"device={device}  corrdiff_ep={dc.get('epoch')} (dist={use_dist})  "
          f"direct_ep={dd.get('epoch')}  cond_ch={cond_ch}")

    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cond_ch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    ocean_t = torch.from_numpy(ocean); n_ocean = int(ocean.sum())
    fields_raw = ds.fields.cpu().numpy(); N = fields_raw.shape[0]

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid),
                  size=min(args.n_frames, len(ds.valid)), replace=False))
    rows = {"corrdiff": [], "direct": []}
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

        # CorrDiff: VCNN mean + residual (+ distance channel)
        v_pred = vcnn.predict(true, pm, ocean)
        parts = [b["cond"], torch.from_numpy(v_pred)]
        if use_dist:
            parts.append(torch.from_numpy(dist_channel(pm)[None]))
        r_cd = ddim_sample_residual(net_cd, torch.cat(parts, dim=0).unsqueeze(0),
                                    ocean_t, diff, device, args.n_draws, args.steps, seed=idx)
        draws_cd = [((v_pred + r.cpu().numpy()) * ocean[None]).astype(np.float32) for r in r_cd]

        # direct: anchor-free field (sampled x0 IS the field — no mean added)
        r_dir = ddim_sample_residual(net_dir, b["cond"].unsqueeze(0), ocean_t, diff, device,
                                     args.n_draws, args.steps, seed=idx)
        draws_dir = [(r.cpu().numpy() * ocean[None]).astype(np.float32) for r in r_dir]

        for tag, draws in (("corrdiff", draws_cd), ("direct", draws_dir)):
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
    lower_better = {"rmse_ms", "rmse_near_pct", "angle", "energy", "crps"}
    n = len(rows["corrdiff"])
    print(f"\n{'metric':<14}{'CorrDiff':>11}{'direct':>11}{'delta':>10}{'t':>7}{'sig':>5}{'winner':>10}")
    summary = {}
    for k in keys:
        a = np.array([r[k] for r in rows["corrdiff"]], float)
        b = np.array([r[k] for r in rows["direct"]], float)
        m = np.isfinite(a) & np.isfinite(b); a, b = a[m], b[m]
        d = b - a                                          # direct - CorrDiff, paired per-frame
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)
        sig = abs(t) > 2
        better_low = d.mean() < 0                          # direct smaller
        win = ("direct" if (better_low if k in lower_better else not better_low) else "CorrDiff") if sig else "tie"
        summary[k] = (float(a.mean()), float(b.mean()), float(d.mean()), float(t), win)
        print(f"{k:<14}{a.mean():>11.4f}{b.mean():>11.4f}{d.mean():>+10.4f}{t:>+7.1f}"
              f"{('*' if sig else ''):>5}{win:>10}")
    out_pt = os.path.join(_root, "Conditional DDPM", "results", f"compare_direct_s{args.seed}.pt")
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save({"rows": rows, "summary": summary,
                "config": {"n_frames": n, "n_draws": args.n_draws, "seed": args.seed,
                           "corrdiff_ckpt": args.corrdiff_ckpt, "direct_ckpt": args.direct_ckpt}}, out_pt)
    print(f"\nlower-is-better: {sorted(lower_better)};  higher-is-better: r_overall/r_angle/r_mag/cov90")
    print(f"'*' = paired |t|>2 (significant, n={n}).  wrote {out_pt}")


if __name__ == "__main__":
    main()
