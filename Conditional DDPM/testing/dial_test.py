"""
THE DIAL TEST — definitive truth-based validation of the sigma-conditioned model (idea 2).

For each frame and each TRUE sensor-noise level sigma_true in {1,5,10}% we corrupt the
observations exactly as the trainer does (noise at path cells, scale = sigma_true * signal
std; VCNN anchored on the noisy obs; obs channels carry the noisy values), then compare:

  corrdiff        no dial (the shipping model) on the noisy obs
  sigma_matched   sigma model, dial = sigma_true      <- the honest setting
  sigma_mis       sigma model, dial = 1% always       <- ablation: wrong dial = overconfident?

Same noise realization per (frame, sigma) across configs (paired). Truth-based metrics
against the CLEAN field: CRPS m/s, RMSE m/s, raw cov@90, spread-skill ratio, and the
near-path / far-field mean ensemble spread (normalized units).

PASS criteria for the dial: (a) sigma_matched keeps SSR/cov@90 ~stable across noise levels
while corrdiff/sigma_mis degrade as noise grows; (b) sigma_matched near-path spread rises
monotonically with sigma_true; (c) RMSE degrades gracefully and comparably for all.

  /venv/main/bin/python dial_test.py --n_frames 20 --n_draws 16 --steps 40
"""
import argparse
import os
import sys

import numpy as np
import torch

_root = "/workspace/ocean"
for _p in (_root, os.path.join(_root, "Conditional DDPM"),
           os.path.join(_root, "Conditional DDPM", "testing"),
           os.path.join(_root, "Utils"), os.path.join(_root, "utils"),
           os.path.join(_root, "DDPM", "model"), os.path.join(_root, "Eddies")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC
import selection_metrics as SM
from select_harness import near_far_masks
from baseline_adapters import VCNNAdapter
from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_corrdiff_v2 import dist_channel

SIGMAS = (0.01, 0.05, 0.10)          # default; override with --sigmas (0 = clean obs)


def load_resid(ckpt, device):
    d = torch.load(ckpt, map_location=device, weights_only=False)
    assert d.get("mean_type", "vcnn") == "vcnn"
    a = d.get("args", {})
    net = UNet(in_ch=2 + d["total_cond"], base_ch=a.get("base_ch", 64),
               time_dim=a.get("time_dim", 256), out_ch=2).to(device)
    net.load_state_dict(d.get("ema", d["model"])); net.eval()
    return net, d.get("use_dist", False), d["cond_ch"], \
        (bool(d.get("noise_cond", False)), float(d.get("noise_max", 0.0))), d.get("epoch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--sigma_ckpt", default="Models/corrdiff_sigma/corrdiff_v2_last.pt")
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--n_frames", type=int, default=20)
    ap.add_argument("--n_draws", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--mis_dial", type=float, default=0.01)
    ap.add_argument("--sigmas", default=None,
                    help="CSV of true noise levels, e.g. '0' for the clean-obs edge case")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="Conditional DDPM/results/dial_test")
    args = ap.parse_args()
    global SIGMAS
    if args.sigmas is not None:
        SIGMAS = tuple(float(x) for x in args.sigmas.split(","))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
    lags = tuple(ck.get("lags", (13, 25))); data_std = float(ck.get("data_std") or 1.0)
    diff = VDiffusion(T=1000, device=device)
    net_c, dist_c, cch, _, _ = load_resid(args.corr_ckpt, device)
    net_s, dist_s, _, sig_cfg, ep_s = load_resid(args.sigma_ckpt, device)
    assert sig_cfg[0], "sigma ckpt has no noise_cond channel"
    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, data_std, device="cpu")
    print(f"device={device}  sigma_ckpt epoch={ep_s} noise_max={sig_cfg[1]}  "
          f"n={args.n_frames}x{args.n_draws}x{args.steps}", flush=True)

    ds = IC.ConditionalOceanDataset(args.raw_pickle, split=args.split, lags=lags,
        data_mean=ck.get("data_mean", 0.0), data_std=data_std,
        path_steps=args.path_steps, deterministic=True)
    ds.cond_ch = cch
    land = ds.land_mask.cpu().numpy().astype(bool); ocean = ~land
    ocean_t = torch.from_numpy(ocean)
    S = float(ds.fields.std())                             # trainer's signal-std scale

    def sample(net, use_dist, cond_noisy, v_pred, pm, idx, dial=None):
        parts = [torch.from_numpy(cond_noisy), torch.from_numpy(v_pred)]
        if use_dist:
            parts.append(torch.from_numpy(dist_channel(pm)[None]))
        if dial is not None:
            H, W = pm.shape
            parts.append(torch.full((1, H, W), dial / (sig_cfg[1] + 1e-8)))
        r = ddim_sample_residual(net, torch.cat(parts, 0).unsqueeze(0), ocean_t, diff,
                                 device, args.n_draws, args.steps, seed=idx)
        return [((v_pred + rr.cpu().numpy()) * ocean[None]).astype(np.float32) for rr in r]

    def score(mem, true, near, far):
        um = SM.all_uncertainty_metrics(mem, true, ocean, levels=(0.9,))
        A = np.stack(mem, 0)
        mu = A.mean(0)
        sp = np.sqrt(A.var(0).sum(0))                      # (H,W) vector std
        return dict(crps=um["crps_uv"] * data_std,
                    rmse=float(np.sqrt(((mu - true) ** 2)[:, ocean].mean())) * data_std,
                    cov90=um["cov_uv_90"], ssr=um["spread_skill_ratio"],
                    sp_near=float(sp[near].mean()), sp_far=float(sp[far].mean()))

    rng = np.random.default_rng(args.seed)
    idxs = sorted(int(x) for x in rng.choice(len(ds.valid), size=min(args.n_frames, len(ds.valid)), replace=False))
    CFGS = ("corrdiff", "sigma_matched", "sigma_mis")
    acc = {(c, s): [] for c in CFGS for s in SIGMAS}
    for fi, idx in enumerate(idxs):
        b = IC.build_cond(ds, idx, args.path_steps, seed=idx)
        true = b["target"].cpu().numpy()
        cond = b["cond"].cpu().numpy()
        pm = cond[2] > 0.5
        near, far = near_far_masks(pm, ocean, 3)
        assert np.allclose(cond[0][pm], true[0][pm], atol=1e-5), "obs channel layout changed"
        for sg in SIGMAS:
            nrng = np.random.default_rng([args.seed, idx, int(sg * 1000)])
            nz = nrng.normal(0, sg * S, true.shape).astype(np.float32)
            true_noisy = true.copy(); true_noisy[:, pm] += nz[:, pm]   # trainer protocol
            cond_noisy = cond.copy(); cond_noisy[0:2][:, pm] = true_noisy[:, pm]
            v_pred = vcnn.predict(true_noisy, pm, ocean)               # anchor on noisy obs
            mem = {"corrdiff": sample(net_c, dist_c, cond_noisy, v_pred, pm, idx),
                   "sigma_matched": sample(net_s, dist_s, cond_noisy, v_pred, pm, idx, dial=sg),
                   "sigma_mis": sample(net_s, dist_s, cond_noisy, v_pred, pm, idx, dial=args.mis_dial)}
            for c in CFGS:
                acc[(c, sg)].append(score(mem[c], true, near, far))
        if (fi + 1) % 5 == 0:
            print(f"  {fi+1}/{len(idxs)}", flush=True)

    os.makedirs(os.path.join(_root, args.out), exist_ok=True)
    hdr = (f"{'config':<15}{'sigma':>7}{'CRPS':>9}{'RMSE':>9}{'cov90':>8}{'SSR':>7}"
           f"{'sp_near':>9}{'sp_far':>8}")
    print("\n" + hdr)
    lines = [hdr]
    for c in CFGS:
        for sg in SIGMAS:
            r = acc[(c, sg)]
            ln = (f"{c:<15}{sg:>7.2f}"
                  f"{np.mean([x['crps'] for x in r]):>9.4f}"
                  f"{np.mean([x['rmse'] for x in r]):>9.4f}"
                  f"{np.mean([x['cov90'] for x in r]):>8.3f}"
                  f"{np.mean([x['ssr'] for x in r]):>7.2f}"
                  f"{np.mean([x['sp_near'] for x in r]):>9.4f}"
                  f"{np.mean([x['sp_far'] for x in r]):>8.4f}")
            print(ln); lines.append(ln)
        print(); lines.append("")
    with open(os.path.join(_root, args.out, "dial_test.md"), "w") as f:
        f.write("# Dial test (truth-based, paired noise realizations)\n\n```\n"
                + "\n".join(lines) + "\n```\n")
    torch.save({"acc": {f"{c}|{s}": v for (c, s), v in acc.items()}, "config": vars(args)},
               os.path.join(_root, args.out, "dial_test.pt"))
    print(f"wrote {args.out}/dial_test.{{md,pt}}")
    print("DIAL_TEST_DONE")


if __name__ == "__main__":
    main()
