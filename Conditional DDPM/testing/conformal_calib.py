"""
Coverage calibration for the winning `coupled_ff` ensemble — SPLIT CONFORMAL on
standardized residuals (Vovk et al.; Lei et al. JASA 2018; Romano et al. NeurIPS 2019).

Problem (from the 200-frame comparison): against RAW ground truth the ensemble is
OVER-CONFIDENT — its 90% interval contains truth only ~44-53% of the time. The spatial
SHAPE of the uncertainty is already good (r_overall ~ 0.50); the interval WIDTHS are
wrong (too narrow), partly because the div-free model cannot represent the raw field's
divergent variability.

We calibrate with a per-cell standardized-residual conformal score:

    per ocean cell & component:  mu = mean_k(draw_k),  sd = std_k(draw_k)
                                 s  = |truth - mu| / sd        (nonconformity score)

On the held-out CALIBRATION split we take q_p = the empirical p-quantile of s. The
calibrated central interval at level p is then  mu +/- q_p * sd. On exchangeable
cal/test data, P(s_test <= q_p) ~ p at every p — a diagonal reliability curve, with a
finite-sample coverage guarantee. Unlike an empirical-PIT recalibration this is
CONTINUOUS (no saturation from the 20-member ensemble) and distribution-free (handles
the heavy-tailed residuals the div-free structural error produces). It preserves the
spread SHAPE (sd) and only rescales it per confidence level.

Point accuracy (mean field: RMSE/angle) and spread-map correlations (r_angle/r_mag/
r_overall) are untouched — calibration adjusts interval widths only.

  python "Conditional DDPM/testing/conformal_calib.py" --n_cal 40 --n_test 100
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_here, os.path.dirname(_here), os.path.join(_root, "Utils"),
           os.path.join(_root, "utils"), os.path.join(_root, "DDPM", "model"), _root):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import infer_cond as IC
import selection_metrics as SM
from select_full import project_prior_channels
from baseline_adapters import VCNNAdapter
from _probe_calib_mag import helmholtz_project
from _probe_calib_all import (load_hetero_magnitude_model,
                              predict_speed_mean_sigma, coupled_magnitude)
from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_corrdiff_v2 import dist_channel

FINE_LEVELS = np.round(np.arange(0.05, 0.96, 0.05), 2)
EPS = 1e-6


def std_residual(draws, truth, ocean):
    """Standardized-residual conformal score s = |truth-mu|/sd per ocean cell &
    component (mu, sd = ensemble mean/std over draws). Returns 1-D array."""
    D = np.stack(draws, axis=0).astype(np.float64)    # (K, 2, H, W)
    mu = D.mean(axis=0); sd = D.std(axis=0) + EPS      # (2, H, W)
    s = np.abs(truth - mu) / sd
    return s[:, ocean].ravel()                         # (2 * n_ocean,)


class Pipeline:
    """Loads coupled_ff once; gen(ds, idx) -> (list of raw-world draws, truth)."""

    def __init__(self, args, device):
        ck = torch.load(args.coupled_ckpt, map_location=device, weights_only=False)
        self.pred_type = ck.get("pred_type"); ca = ck.get("args", {})
        self.lags = tuple(ck.get("lags", (13, 25)))
        self.cond_ch = ck.get("cond_ch", 10)
        self.data_std = float(ck.get("data_std") or 1.0)
        self.n_obs = 3 if self.cond_ch <= 10 else 4
        self.n_prior = 2 * len(self.lags)
        self.net = IC.StreamFunctionUNet(in_ch=2, base_ch=ca.get("base_ch", 64),
            time_dim=ca.get("time_dim", 256), cond_ch=self.cond_ch).to(device)
        self.net.load_state_dict(ck["model"]); self.net.eval()
        self.diffusion = IC.DDPM(T=ca.get("T", 1000),
            beta_schedule=ca.get("schedule", "cosine"), device=device,
            noise_type=ca.get("noise_type", "div_free"),
            spectral_filter=ck.get("spectral_filter", None))
        self.het = load_hetero_magnitude_model(args.hetero_ckpt, device)
        self.vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir,
                                self.data_std, device="cpu")
        self.sargs = argparse.Namespace(pred_type=self.pred_type,
            inference_steps=args.coupled_steps, capture_every=10 ** 9,
            n_ensemble=args.n_draws)
        self.device = device
        self.mode = getattr(args, "candidate", "coupled_ff")
        if self.mode in ("corrdiff", "hybrid"):   # residual diffusion (and hybrid on top)
            dk = torch.load(args.corrdiff_ckpt, map_location=device, weights_only=False)
            self.cd_cond_ch = dk["cond_ch"]; cd_total = dk["total_cond"]
            self.cd_use_dist = dk.get("use_dist", False)
            assert dk.get("mean_type", "vcnn") == "vcnn", "corrdiff ckpt must be VCNN-anchored"
            dda = dk.get("args", {})
            self.cd_net = UNet(in_ch=2 + cd_total, base_ch=dda.get("base_ch", 64),
                               time_dim=dda.get("time_dim", 256), out_ch=2).to(device)
            self.cd_net.load_state_dict(dk.get("ema", dk["model"])); self.cd_net.eval()
            self.cd_diff = VDiffusion(T=dda.get("T", 1000), device=device)
            self.corrdiff_steps = args.corrdiff_steps
        if self.mode == "hybrid":                 # + anchor-free direct (anomaly source)
            dd_ = torch.load(args.direct_ckpt, map_location=device, weights_only=False)
            assert dd_["cond_ch"] == self.cd_cond_ch, "corrdiff/direct cond layouts differ"
            dad = dd_.get("args", {})
            self.dir_net = UNet(in_ch=2 + dd_["cond_ch"], base_ch=dad.get("base_ch", 64),
                                time_dim=dad.get("time_dim", 256), out_ch=2).to(device)
            self.dir_net.load_state_dict(dd_.get("ema", dd_["model"])); self.dir_net.eval()

    def gen(self, ds, idx, ocean_np, land_np, path_steps):
        if self.mode in ("corrdiff", "hybrid"):   # VCNN mean + residual draws (+ hybrid)
            ds.cond_ch = self.cd_cond_ch
            b = IC.build_cond(ds, idx, path_steps, seed=idx)
            true_raw = b["target"].cpu().numpy()
            pm = b["path_mask"]
            pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
            v_pred = self.vcnn.predict(true_raw, pm, ocean_np)
            parts = [b["cond"], torch.from_numpy(v_pred)]
            if self.cd_use_dist:
                parts.append(torch.from_numpy(dist_channel(pm)[None]))
            cond_aug = torch.cat(parts, dim=0).unsqueeze(0)
            ocean_t = torch.from_numpy(ocean_np)
            res = ddim_sample_residual(self.cd_net, cond_aug, ocean_t, self.cd_diff,
                                       self.device, n_draws=self.sargs.n_ensemble,
                                       steps=self.corrdiff_steps, seed=idx)
            draws = [((v_pred + r.cpu().numpy()) * ocean_np[None]).astype(np.float32)
                     for r in res]
            if self.mode == "hybrid":             # CorrDiff mean + direct anomalies
                r_dir = ddim_sample_residual(self.dir_net, b["cond"].unsqueeze(0), ocean_t,
                                             self.cd_diff, self.device,
                                             n_draws=self.sargs.n_ensemble,
                                             steps=self.corrdiff_steps, seed=idx)
                d_dir = [(r.cpu().numpy() * ocean_np[None]).astype(np.float32) for r in r_dir]
                cd_mean = np.mean(draws, axis=0); dir_mean = np.mean(d_dir, axis=0)
                draws = [((cd_mean + (d - dir_mean)) * ocean_np[None]).astype(np.float32)
                         for d in d_dir]
            return draws, true_raw
        ds.cond_ch = self.cond_ch
        b = IC.build_cond(ds, idx, path_steps, seed=idx)
        true_raw = b["target"].cpu().numpy()
        pm = b["path_mask"]
        pm = (pm.cpu().numpy() if torch.is_tensor(pm) else np.asarray(pm)).astype(bool)
        cond = project_prior_channels(b["cond"], self.n_obs, self.n_prior, ocean_np)
        _, _, members = IC.ensemble_infer(self.net, self.diffusion, cond, land_np,
                                          self.sargs, self.device, base_seed=idx)
        het_net, hsm, hss, het_clip = self.het
        mu_n, sig_n = predict_speed_mean_sigma(het_net, hsm, hss, land_np,
                                               self.data_std, self.device, cond, het_clip)
        d = coupled_magnitude(members, mu_n, sig_n, ocean_np)
        coupled = [helmholtz_project(x, ocean_np) for x in d]
        v_pred = self.vcnn.predict(true_raw, pm, ocean_np)
        div_part = (v_pred.astype(np.float64)
                    - helmholtz_project(v_pred.astype(np.float64), ocean_np)).astype(np.float32)
        cff = [(x + div_part).astype(np.float32) for x in coupled]
        if self.mode == "vcnn_centered":          # CorrDiff-style hybrid
            cff_mean = np.mean(cff, axis=0)
            cff = [((v_pred + (c - cff_mean)) * ocean_np[None]).astype(np.float32)
                   for c in cff]
        return cff, true_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupled_ckpt", default="Models/StreamFn_Cond_x0_mag_spread.pt")
    ap.add_argument("--hetero_ckpt",
                    default="Magnitude/checkpoints_cond_mag_hetero_v2/best_cond_magnitude_hetero.pt")
    ap.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    ap.add_argument("--vcnn_module_dir", default="Models")
    ap.add_argument("--corrdiff_ckpt", default="Models/corrdiff_dist/corrdiff_v2_last.pt")
    ap.add_argument("--direct_ckpt", default="Models/direct/direct_last.pt")
    ap.add_argument("--corrdiff_steps", type=int, default=50)
    ap.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--n_cal", type=int, default=40, help="calibration frames (val split)")
    ap.add_argument("--n_test", type=int, default=100, help="eval frames (test split)")
    ap.add_argument("--n_draws", type=int, default=20)
    ap.add_argument("--coupled_steps", type=int, default=50)
    ap.add_argument("--path_steps", type=int, default=90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidate", default="hybrid",
                    choices=["coupled_ff", "vcnn_centered", "corrdiff", "hybrid"])
    ap.add_argument("--out_dir", default="Conditional DDPM/results/conformal")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    pipe = Pipeline(args, device)

    ds_cal = IC.ConditionalOceanDataset(args.raw_pickle, split=1, lags=pipe.lags,
        data_mean=0.0, data_std=pipe.data_std, path_steps=args.path_steps,
        deterministic=True)
    ds_test = IC.ConditionalOceanDataset(args.raw_pickle, split=2, lags=pipe.lags,
        data_mean=0.0, data_std=pipe.data_std, path_steps=args.path_steps,
        deterministic=True)
    land_np = ds_cal.land_mask.cpu().numpy().astype(bool); ocean_np = ~land_np

    rng = np.random.default_rng(args.seed)
    cal_idx = sorted(int(x) for x in rng.choice(len(ds_cal.valid),
                     size=min(args.n_cal, len(ds_cal.valid)), replace=False))
    test_idx = sorted(int(x) for x in rng.choice(len(ds_test.valid),
                      size=min(args.n_test, len(ds_test.valid)), replace=False))
    print(f"device={device}  cal={len(cal_idx)} (val)  test={len(test_idx)} (test)  "
          f"draws={args.n_draws}", flush=True)

    # nominal (uncalibrated) threshold: sigmas for a central-p Gaussian interval
    t_nom = {p: float(norm.ppf((1 + p) / 2)) for p in FINE_LEVELS}

    # ---- 1. calibration split: collect standardized-residual scores ----
    s_cal = []
    for i, idx in enumerate(cal_idx):
        draws, truth = pipe.gen(ds_cal, idx, ocean_np, land_np, args.path_steps)
        s_cal.append(std_residual(draws, truth, ocean_np))
        print(f"  cal {i+1}/{len(cal_idx)}", flush=True)
    s_cal = np.concatenate(s_cal)
    # conformal thresholds: q_p = p-quantile of the calibration scores (in sd units)
    q = {p: float(np.quantile(s_cal, p)) for p in FINE_LEVELS}

    # ---- 2. test split: scores (for reliability) + raw scoring metrics ----
    s_test = []
    crps = eng = sskill = 0.0
    for i, idx in enumerate(test_idx):
        draws, truth = pipe.gen(ds_test, idx, ocean_np, land_np, args.path_steps)
        s_test.append(std_residual(draws, truth, ocean_np))
        m = SM.all_uncertainty_metrics(draws, truth, ocean_np, levels=(0.9,))
        crps += m["crps_uv"]; eng += m["energy_score"]
        sskill += m["spread_skill_ratio"]
        print(f"  test {i+1}/{len(test_idx)}", flush=True)
    s_test = np.concatenate(s_test)
    nt = len(test_idx)
    crps /= nt; eng /= nt; sskill /= nt

    # ---- 3. reliability: before = nominal Gaussian interval mu±t_p·sd;
    #                       after  = conformal interval  mu±q_p·sd ----
    rel_before = {p: float((s_test <= t_nom[p]).mean()) for p in FINE_LEVELS}
    rel_after = {p: float((s_test <= q[p]).mean()) for p in FINE_LEVELS}
    mae_b = float(np.mean([abs(rel_before[p] - p) for p in FINE_LEVELS]))
    mae_a = float(np.mean([abs(rel_after[p] - p) for p in FINE_LEVELS]))

    def at(d, p):  # nearest grid level
        return d[FINE_LEVELS[int(np.argmin(np.abs(FINE_LEVELS - p)))]]
    print(f"\n=== {args.candidate} coverage vs RAW truth ({nt} test frames) ===")
    print(f"  BEFORE  cov@50={at(rel_before,.5):.2f} cov@80={at(rel_before,.8):.2f} "
          f"cov@90={at(rel_before,.9):.2f}   reliability-MAE={mae_b:.3f}")
    print(f"  AFTER   cov@50={at(rel_after,.5):.2f} cov@80={at(rel_after,.8):.2f} "
          f"cov@90={at(rel_after,.9):.2f}   reliability-MAE={mae_a:.3f}")
    print(f"  (raw ensemble) CRPS={crps:.3f} energy={eng:.3f} spread/skill={sskill:.2f}")
    print(f"  conformal width @90: {at(q,.9):.2f} sd  (vs Gaussian-nominal "
          f"{at(t_nom,.9):.2f} sd) -> {at(q,.9)/at(t_nom,.9):.1f}x inflation")
    print("  point accuracy (RMSE/angle) and r_angle/r_mag/r_overall are UNCHANGED.")

    # ---- 4. reliability figure ----
    fig, ax = plt.subplots(figsize=(5.2, 5))
    xs = list(FINE_LEVELS)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(xs, [rel_before[p] for p in xs], "o-", color="#c0392b",
            label=f"before (MAE {mae_b:.2f}, over-confident)")
    ax.plot(xs, [rel_after[p] for p in xs], "s-", color="#27ae60",
            label=f"after conformal (MAE {mae_a:.2f})")
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage")
    ax.set_title(f"{args.candidate} reliability vs RAW truth\n(split conformal, standardized residuals)")
    ax.legend(loc="upper left", fontsize=8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.3); ax.set_aspect("equal")
    out_png = os.path.join(args.out_dir, f"reliability_{args.candidate}.png")
    fig.savefig(out_png, dpi=120, bbox_inches="tight"); plt.close(fig)

    with open(os.path.join(args.out_dir, f"conformal_{args.candidate}.md"), "w") as f:
        f.write(f"# Coverage calibration — {args.candidate} (split conformal, std residuals)\n\n"
                f"Conformal thresholds fit on {len(cal_idx)} val frames, evaluated on "
                f"{nt} test frames (vs RAW ground truth). Lei et al. JASA 2018.\n\n"
                f"| | cov@50 | cov@80 | cov@90 | reliability MAE |\n|---|---|---|---|---|\n"
                f"| before | {at(rel_before,.5):.2f} | {at(rel_before,.8):.2f} "
                f"| {at(rel_before,.9):.2f} | {mae_b:.3f} |\n"
                f"| after  | {at(rel_after,.5):.2f} | {at(rel_after,.8):.2f} "
                f"| {at(rel_after,.9):.2f} | {mae_a:.3f} |\n\n"
                f"Raw ensemble scoring (unchanged by recalibration): "
                f"CRPS {crps:.3f}, energy {eng:.3f}, spread/skill {sskill:.2f}.\n\n"
                f"Point accuracy (mean field: RMSE/angle) and spread-map correlations "
                f"(r_angle/r_mag/r_overall) are unchanged — recalibration adjusts "
                f"interval widths only.\n")
    print(f"\nwrote {out_png} and conformal.md")


if __name__ == "__main__":
    main()
