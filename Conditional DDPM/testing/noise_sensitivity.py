"""
Sensor-noise robustness sweep for CorrDiff. Injects Gaussian noise into the OBSERVED
cells (the robot's noisy measurements) at inference — corrupting both the VCNN mean and
the residual model's obs channels the SAME way — and measures how accuracy and
uncertainty calibration degrade. Truth (for scoring) and the empirical spread reference
stay CLEAN: sensor noise corrupts what we KNOW, not reality.

Noise is expressed as a fraction of the current-field signal std (interpretable, unit-free).

  python "Conditional DDPM/testing/noise_sensitivity.py" --n_frames 40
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
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=40)
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--corrdiff_steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--n_emp", type=int, default=40)
    ap.add_argument("--guard", type=int, default=48)
    ap.add_argument("--min_sep", type=int, default=12)
    ap.add_argument("--prior_weight", type=float, default=1.0)
    ap.add_argument("--near_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise_fracs", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.4, 0.8])   # fraction of signal std
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    lags = tuple(ck.get("lags", (13, 25))); data_std = float(ck.get("data_std") or 1.0)
    dk = torch.load(args.corrdiff_ckpt, map_location=device, weights_only=False)
    cd_cond_ch = dk["cond_ch"]; cd_total = dk["total_cond"]; dda = dk.get("args", {})
    cd_use_dist = dk.get("use_dist", False)
    assert dk.get("mean_type", "vcnn") == "vcnn", "expects a VCNN-anchored corrdiff ckpt"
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
    fields_raw = ds.fields.cpu().numpy().copy(); N = fields_raw.shape[0]  # CLEAN reference
    # .copy(): ds.fields is mutated in-place during the noise loop below; without the copy
    # the "clean" reference would alias the mutated tensor (audit fix — was latent, now safe)
    S = float(np.sqrt((fields_raw[:, :, ocean] ** 2).mean()))            # signal std (native units)
    print(f"device={device}  frames={args.n_frames}  signal_std(native)={S:.4f}  "
          f"data_std={data_std:.4f}  noise_fracs={args.noise_fracs}", flush=True)

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid),
                  size=min(args.n_frames, len(ds.valid)), replace=False))
    acc = {f: {"rmse_ms": [], "rmse_near": [], "angle": [], "r_overall": [],
               "r_angle": [], "cov90": [], "energy": []} for f in args.noise_fracs}

    for fi, idx in enumerate(idxs):
        src_f = int(ds.valid[idx])
        clean = ds.fields[src_f].clone()
        b0 = IC.build_cond(ds, idx, args.path_steps, seed=idx)      # for pm (field-independent)
        pm = b0["path_mask"]; pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        pm_t = torch.from_numpy(pm)
        true_raw = clean.cpu().numpy()                              # CLEAN truth for scoring
        near, far = near_far_masks(pm, ocean, args.near_k)
        pm_ocean = pm & ocean
        emp = empirical_neighbours(fields_raw, true_raw, pm_ocean, ocean, src_f, lags,
                                   args.n_emp, args.guard, args.min_sep, args.prior_weight,
                                   n_ocean, N)                      # CLEAN empirical reference
        ang_emp = directional_spread(emp, ocean); all_emp = vector_spread(emp, ocean, "abs")

        for fj, frac in enumerate(args.noise_fracs):
            sigma = frac * S
            noisy = clean.clone()
            if sigma > 0:
                # per-(frame, level) rng: noise realization independent of n_frames and
                # of the other levels (audit fix — was one shared stream)
                nrng = np.random.default_rng([args.seed, idx, fj])
                nz = torch.from_numpy(nrng.normal(0, sigma, clean.shape).astype(np.float32))
                noisy[:, pm_t] = clean[:, pm_t] + nz[:, pm_t]       # noise at OBSERVED cells only
            ds.fields[src_f] = noisy                                # obs channels see noise
            b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
            ds.fields[src_f] = clean                                # restore immediately
            v_pred = vcnn.predict(b["target"].cpu().numpy(), pm, ocean)   # VCNN sees noisy obs
            parts = [b["cond"], torch.from_numpy(v_pred)]
            if cd_use_dist:
                parts.append(torch.from_numpy(dist_channel(pm)[None]))
            cond_aug = torch.cat(parts, dim=0).unsqueeze(0)
            res = ddim_sample_residual(cd_net, cond_aug, ocean_t, cd_diff, device,
                                       n_draws=args.n_draws, steps=args.corrdiff_steps, seed=idx)
            draws = [((v_pred + r.cpu().numpy()) * ocean[None]).astype(np.float32) for r in res]
            am = accuracy_metrics(draws, true_raw, ocean, near, far, data_std)
            um = SM.all_uncertainty_metrics(draws, true_raw, ocean, levels=(0.9,))
            acc[frac]["rmse_ms"].append(np.sqrt(am["mse_m2"]))
            acc[frac]["rmse_near"].append(am["rmse_near_pct"])
            acc[frac]["angle"].append(am["angle_all_deg"])
            acc[frac]["cov90"].append(um["cov_uv_90"]); acc[frac]["energy"].append(um["energy_score"])
            acc[frac]["r_overall"].append(pcorr(all_emp[ocean], vector_spread(draws, ocean, "abs")[ocean]))
            acc[frac]["r_angle"].append(pcorr(ang_emp[ocean], directional_spread(draws, ocean)[ocean]))
        if (fi + 1) % 10 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    print("\n=== CorrDiff sensor-noise robustness (noise = % of signal std) ===")
    print(f"{'noise%':>7} {'RMSE m/s':>9} {'RMSE_near%':>11} {'angle°':>8} "
          f"{'r_overall':>10} {'r_angle':>8} {'cov@90':>7} {'energy':>7}")
    for frac in args.noise_fracs:
        a = acc[frac]
        print(f"{frac*100:>6.0f}% {np.mean(a['rmse_ms']):>9.4f} {np.mean(a['rmse_near']):>11.1f} "
              f"{np.mean(a['angle']):>8.1f} {np.nanmean(a['r_overall']):>10.3f} "
              f"{np.nanmean(a['r_angle']):>8.3f} {np.mean(a['cov90']):>7.2f} {np.mean(a['energy']):>7.3f}")


if __name__ == "__main__":
    main()
