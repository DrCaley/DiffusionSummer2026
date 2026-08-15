"""
Attenuation diagnostic for the uncertainty-map calibration correlation (r_angle/r_mag/
r_overall) of CorrDiff. Both the MODEL spread map (from n_draws) and the EMPIRICAL
reference (from n_emp neighbours) are noisy estimates; measurement noise attenuates
Pearson r toward 0. This sweeps n_draws x n_emp to see how much of the gap from 1.0 is
recoverable estimation noise vs. a real model limit.

Efficiency: sample MAX_DRAWS residuals ONCE per frame, score nested subsets [:20],[:50],
[:100]; call empirical_neighbours once per n_emp level. Same math as select_full.score().

  python "Conditional DDPM/testing/r_diagnostic.py" --n_frames 60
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
from select_harness import empirical_neighbours
from _probe_calib_mag import pcorr, directional_spread, magnitude_spread, vector_spread
from baseline_adapters import VCNNAdapter
from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_corrdiff_v2 import dist_channel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=60)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--corrdiff_steps", type=int, default=50)
    ap.add_argument("--guard", type=int, default=48)
    ap.add_argument("--min_sep", type=int, default=12)
    ap.add_argument("--prior_weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draw_levels", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--emp_levels", type=int, nargs="+", default=[40, 80, 120])
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    lags = tuple(ck.get("lags", (13, 25))); data_std = float(ck.get("data_std") or 1.0)
    dk = torch.load(args.corrdiff_ckpt, map_location=device, weights_only=False)
    cd_cond_ch = dk["cond_ch"]; cd_total = dk["total_cond"]; dda = dk.get("args", {})
    cd_use_dist = dk.get("use_dist", False)
    cd_net = UNet(in_ch=2 + cd_total, base_ch=dda.get("base_ch", 64),
                  time_dim=dda.get("time_dim", 256), out_ch=2).to(device)
    cd_net.load_state_dict(dk.get("ema", dk["model"])); cd_net.eval()
    cd_diff = VDiffusion(T=dda.get("T", 1000), device=device)
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")

    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cd_cond_ch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    ocean_t = torch.from_numpy(ocean); n_ocean = int(ocean.sum())
    fields_raw = ds.fields.cpu().numpy(); N = fields_raw.shape[0]
    max_draws = max(args.draw_levels)

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid),
                  size=min(args.n_frames, len(ds.valid)), replace=False))
    print(f"device={device}  frames={len(idxs)}  max_draws={max_draws}  "
          f"draw_levels={args.draw_levels}  emp_levels={args.emp_levels}", flush=True)

    acc = {(D, E): {"r_angle": [], "r_mag": [], "r_overall": []}
           for D in args.draw_levels for E in args.emp_levels}
    for fi, idx in enumerate(idxs):
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true_raw = b["target"].cpu().numpy()
        pm = b["path_mask"]; pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        src_f = int(ds.valid[idx]); pm_ocean = pm & ocean
        v_pred = vcnn.predict(true_raw, pm, ocean)
        parts = [b["cond"], torch.from_numpy(v_pred)]
        if cd_use_dist:
            parts.append(torch.from_numpy(dist_channel(pm)[None]))
        cond_aug = torch.cat(parts, dim=0).unsqueeze(0)
        res = ddim_sample_residual(cd_net, cond_aug, ocean_t, cd_diff, device,
                                   n_draws=max_draws, steps=args.corrdiff_steps, seed=idx)
        draws = [((v_pred + r.cpu().numpy()) * ocean[None]).astype(np.float32) for r in res]
        # model spread maps for each draw-count (nested subsets of the SAME draws)
        mmaps = {D: (directional_spread(draws[:D], ocean),
                     magnitude_spread(draws[:D], ocean, "abs"),
                     vector_spread(draws[:D], ocean, "abs")) for D in args.draw_levels}
        for E in args.emp_levels:
            emp = empirical_neighbours(fields_raw, true_raw, pm_ocean, ocean, src_f, lags,
                                       E, args.guard, args.min_sep, args.prior_weight, n_ocean, N)
            ang_emp = directional_spread(emp, ocean)
            mag_emp = magnitude_spread(emp, ocean, "abs")
            all_emp = vector_spread(emp, ocean, "abs")
            for D in args.draw_levels:
                dm, mm, vm = mmaps[D]
                acc[(D, E)]["r_angle"].append(pcorr(ang_emp[ocean], dm[ocean]))
                acc[(D, E)]["r_mag"].append(pcorr(mag_emp[ocean], mm[ocean]))
                acc[(D, E)]["r_overall"].append(pcorr(all_emp[ocean], vm[ocean]))
        if (fi + 1) % 10 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    for metric in ("r_overall", "r_angle", "r_mag"):
        print(f"\n=== {metric}  (rows = n_draws, cols = n_emp) ===")
        print("draws\\emp " + "".join(f"{E:>9}" for E in args.emp_levels))
        for D in args.draw_levels:
            print(f"{D:>8} " + "".join(f"{np.nanmean(acc[(D,E)][metric]):>9.3f}"
                                       for E in args.emp_levels))
    d0, e0 = args.draw_levels[0], args.emp_levels[0]
    dM, eM = args.draw_levels[-1], args.emp_levels[-1]
    print(f"\nCorner move ({d0}draws/{e0}emp -> {dM}draws/{eM}emp):")
    for metric in ("r_overall", "r_angle", "r_mag"):
        lo = np.nanmean(acc[(d0, e0)][metric]); hi = np.nanmean(acc[(dM, eM)][metric])
        print(f"  {metric:10s} {lo:.3f} -> {hi:.3f}  (+{hi-lo:.3f})")


if __name__ == "__main__":
    main()
