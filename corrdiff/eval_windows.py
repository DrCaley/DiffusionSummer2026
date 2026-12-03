"""
Evaluate one fold (experiments 01 and 02) on fixed cases: VCNN-Residual, V-CNN alone, GP.

1. The fold's validation B (training region, val hours) fits one split-conformal factor per
   probabilistic method: k = q_0.90(|error| / sigma) / 1.6449, pooled over ocean cells and
   both components, so k * sigma gives 90% central coverage.
2. Test cases, the same for every fold: the four sites at the same test hours, with
   identical paths for every method. The fold's own site is unseen; the other three are
   seen places. Paired tests compare the methods at the fold's site.

Metrics, all in m/s except angle (deg) and coverage:
    rmse_vector     sqrt(mean over ocean cells of du^2 + dv^2)   (headline, as benchmark/score.py)
    rmse_component  ddpm_library.metrics.rmse = rmse_vector / sqrt(2)
    angle, crps (Gaussian), cov90_raw, cov90_cal, ssr     from ddpm_library.metrics
CRPS and coverage use the calibrated sigma; the V-CNN is deterministic (CRPS = MAE).
Eddy activity of a case = share of the window's inner ocean cells where the true Okubo-Weiss
parameter W < -0.2 * std(W over the whole island's inner ocean cells at that hour) -- the
definition behind results/dataset_design/headland_windows.png. Results are reported for all
cases and for each site's most eddy-active third (fixed before the run, not tuned).

    PYTHONPATH=<DDPMLibrary>/src python corrdiff/eval_windows.py --fold ramhead \
        --vcnn_ckpt Models/exp01/vcnn/vcnn_best.pt \
        --residual_ckpt Models/exp01/residual/residual_last.pt --out_dir results/exp01
"""

import argparse
import csv
import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, ".."))
for _p in (_root, os.path.join(_root, "common"), os.path.join(_root, "baselines"), _here):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import ddpm_library.metrics as M                     # needs DDPMLibrary/src on PYTHONPATH
from baseline_adapters import GPAdapter
from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_vcnn_residual import IN_CH, load_vcnn, vcnn_mean
from window_dataset import FullIsland, CaseWindows

Z90 = 1.6448536269514722                             # two-sided 90% normal quantile
OW_FACTOR = 0.2
SITE_NAMES = {"ramhead": "Ram Head", "north_passage": "north passage",
              "east_bays": "east bays", "west_edge": "west edge"}
# One BLAS / OpenMP thread per GP worker. Left at the default, each worker started 64
# OpenBLAS threads on a 7.7-core box, which made the GP about 250x slower (6.1 h in
# experiment 01). Per-case errors agree within 2e-5 m/s (floating-point summation order;
# checked on experiment 01's 800 test cases); the conformal factor is unchanged.
GP_WORKER_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def island_eddy_mask(isl, t):
    """(329, 242) bool: inner ocean cells with W < -0.2 std(W) over the island at hour t."""
    from scipy import ndimage as ndi
    u, v = (np.asarray(isl.fields[t, c], dtype=np.float64) for c in (0, 1))   # axis 0 = x, 1 = y
    ux, uy = np.gradient(u, axis=0), np.gradient(u, axis=1)
    vx, vy = np.gradient(v, axis=0), np.gradient(v, axis=1)
    W = (ux - vy) ** 2 + (vx + uy) ** 2 - (vx - uy) ** 2
    inner = isl.ocean & ndi.binary_erosion(isl.ocean, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    return (W < -OW_FACTOR * W[inner].std()) & inner, inner


def load_residual(path, isl, fold, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key, want in (("dataset_id", isl.dataset_id), ("fold", fold), ("in_ch", IN_CH)):
        if ck.get(key) != want:
            raise ValueError(f"residual checkpoint {key}={ck.get(key)!r}, need {want!r}")
    if ck.get("val_cases_id", isl.val_cases_id) != isl.val_cases_id:   # absent before exp 02
        raise ValueError(f"residual checkpoint val_cases_id={ck['val_cases_id']!r}, "
                         f"need {isl.val_cases_id!r}")
    a = ck["args"]
    net = UNet(in_ch=IN_CH, base_ch=a["base_ch"], time_dim=a["time_dim"], out_ch=2)
    net.load_state_dict(ck["ema"])
    net.eval().to(device)
    return net, ck


def _gp_one(job):
    import warnings
    warnings.filterwarnings("ignore")
    target, path_mask, ocean = job
    mu, sd = GPAdapter(n_restarts=1, seed=0).predict(target, path_mask, ocean)
    return mu, sd


def chlast(x):
    """(2, H, W) -> (H, W, 2)."""
    return np.moveaxis(x, 0, -1)


def metrics(mean, sigma_raw, k, truth, ocean, data_std):
    """All metrics for one case; arrays (2, H, W) in normalised units, ocean (H, W) bool."""
    m, t = chlast(mean) * data_std, chlast(truth) * data_std
    s_raw = chlast(sigma_raw) * data_std if sigma_raw is not None else np.zeros_like(m)
    s_cal = s_raw * k
    d = (m - t)[ocean]
    out = {"rmse_vector": float(np.sqrt((d ** 2).sum(-1).mean())),
           "rmse_component": M.rmse(m, t, ocean),
           "angle": M.angle_error(m, t, ocean),
           "crps": M.crps_gaussian(m, s_cal, t, ocean)}
    if sigma_raw is not None:
        out.update(cov90_raw=M.coverage(m, s_raw, t, 0.90, ocean),
                   cov90_cal=M.coverage(m, s_cal, t, 0.90, ocean),
                   ssr=M.spread_skill_ratio(m, s_cal, t, ocean))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Datasets/full_island")
    p.add_argument("--fold", default="ramhead")
    p.add_argument("--vcnn_ckpt", default="Models/exp01/vcnn/vcnn_best.pt")
    p.add_argument("--residual_ckpt", default="Models/exp01/residual/residual_last.pt")
    p.add_argument("--n_draws", type=int, default=20)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--gp_workers", type=int, default=8)
    p.add_argument("--out_dir", default="results/exp01")
    p.add_argument("--smoke", action="store_true", help="8 val_b and 8 test cases, 4 draws x 8 steps")
    args = p.parse_args()
    if args.smoke:
        args.n_draws, args.steps = 4, 8
    os.makedirs(args.out_dir, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    isl = FullIsland(args.data)
    vcnn, vck = load_vcnn(args.vcnn_ckpt, isl, args.fold, device)
    net, rck = load_residual(args.residual_ckpt, isl, args.fold, device)
    if rck["vcnn_epoch"] != vck["epoch"] or os.path.abspath(rck["vcnn_ckpt"]) != os.path.abspath(args.vcnn_ckpt):
        raise ValueError("residual model was trained against a different V-CNN checkpoint")
    diff = VDiffusion(T=rck["args"]["T"], device=device)
    lim = 8 if args.smoke else None
    t_start = time.time()

    def run(split):
        """Per case: truth, ocean, V-CNN mean, ensemble mean and raw sigma, GP mean and sigma."""
        ds = CaseWindows(isl, split, fold=args.fold, limit=lim)
        rows = []
        for i in range(len(ds)):
            s = ds[i]
            oc_np = s["ocean"][0] > 0.5
            vin = torch.from_numpy(s["vin5"])[None].to(device)
            ocd = torch.from_numpy(s["ocean"])[None].to(device)
            mean = vcnn_mean(vcnn, vin, ocd)
            cond = torch.cat([torch.from_numpy(s["obs4"])[None].to(device), mean], dim=1)
            res = ddim_sample_residual(net, cond, torch.from_numpy(oc_np), diff, device,
                                       n_draws=args.n_draws, steps=args.steps, seed=s["case_id"])
            draws = (mean + res).cpu().numpy()
            rows.append({"case": ds.cases[i], "truth": s["target"], "ocean": oc_np,
                         "path": s["obs4"][2] > 0.5, "vcnn": mean[0].cpu().numpy(),
                         "ens_mean": draws.mean(0), "ens_sd": draws.std(0)})
            if (i + 1) % 50 == 0:
                print(f"  {split}: {i + 1}/{len(ds)} sampled ({time.time() - t_start:.0f}s)", flush=True)
        jobs = [(r["truth"], r["path"], r["ocean"]) for r in rows]
        os.environ.update(GP_WORKER_ENV)                 # inherited by the spawned workers
        with mp.get_context("spawn").Pool(args.gp_workers) as pool:
            gp = pool.map(_gp_one, jobs)
        for r, (mu, sd) in zip(rows, gp):
            r["gp_mean"], r["gp_sd"] = mu, sd
        return rows

    def fit_k(rows, mk, sk):
        z = np.concatenate([(np.abs(r[mk] - r["truth"]) / np.maximum(r[sk], 1e-12))[:, r["ocean"]].ravel()
                            for r in rows])
        n = z.size
        q = np.quantile(z, min(1.0, np.ceil((n + 1) * 0.90) / n))
        return float(q / Z90)

    val = run("val_b")
    k_res, k_gp = fit_k(val, "ens_mean", "ens_sd"), fit_k(val, "gp_mean", "gp_sd")
    print(f"conformal factors (validation B, {len(val)} cases): VCNN-Residual {k_res:.4f}, GP {k_gp:.4f}")
    test = run("test")

    per_case, eddy_cache = [], {}
    for r in test:
        c, o, d = r["case"], r["ocean"], isl.data_std
        if c["hour"] not in eddy_cache:
            eddy_cache[c["hour"]] = island_eddy_mask(isl, c["hour"])
        em, inner = eddy_cache[c["hour"]]
        sl = (slice(c["x0"], c["x0"] + isl.wx), slice(c["y0"], c["y0"] + isl.wy))
        eddy = float(em[sl].sum() / max(inner[sl].sum(), 1))
        for method, mean, sd, k in (("vcnn_residual", r["ens_mean"], r["ens_sd"], k_res),
                                    ("vcnn", r["vcnn"], None, 1.0),
                                    ("gp", r["gp_mean"], r["gp_sd"], k_gp)):
            row = {"case": c["id"], "site": c["site"], "hour": c["hour"], "method": method,
                   "eddy_share": eddy}
            row.update(metrics(mean, sd, k, r["truth"], o, d))
            per_case.append(row)

    keys = ["rmse_vector", "rmse_component", "angle", "crps", "cov90_raw", "cov90_cal", "ssr"]
    summary = {"conformal": {"vcnn_residual": k_res, "gp": k_gp, "fit_on": f"val_b ({len(val)} cases)"},
               "dataset_id": isl.dataset_id, "val_cases_id": isl.val_cases_id,
               "fold": args.fold, "n_draws": args.n_draws,
               "steps": args.steps, "groups": []}
    for site in dict.fromkeys(r["site"] for r in per_case):
        shares = np.array([r["eddy_share"] for r in per_case if r["site"] == site and r["method"] == "vcnn"])
        cut = float(np.quantile(shares, 2 / 3)) if len(shares) else 0.0
        summary.setdefault("eddy_top_third_cut", {})[site] = cut
        for subset in ("all", "eddy_top_third"):
            for method in ("vcnn_residual", "vcnn", "gp"):
                sel = [r for r in per_case if r["site"] == site and r["method"] == method
                       and (subset == "all" or r["eddy_share"] >= cut)]
                if not sel:
                    continue
                g = {"site": site, "subset": subset, "method": method, "n": len(sel)}
                for k in keys:
                    vals = np.array([r.get(k, np.nan) for r in sel], float)
                    g[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else None
                    g[k + "_std"] = float(np.nanstd(vals)) if np.isfinite(vals).any() else None
                summary["groups"].append(g)

    from scipy.stats import ttest_rel
    held = args.fold                                      # the fold's unseen site
    tests = {}
    for other in ("vcnn", "gp"):
        for k in ("rmse_vector", "crps"):
            a = {r["case"]: r[k] for r in per_case if r["site"] == held and r["method"] == "vcnn_residual"}
            b = {r["case"]: r[k] for r in per_case if r["site"] == held and r["method"] == other}
            ids = sorted(a)
            if len(ids) > 2:
                res = ttest_rel([a[i] for i in ids], [b[i] for i in ids])
                tests[f"vcnn_residual_vs_{other}_{k}"] = {
                    "mean_diff": float(np.mean([a[i] - b[i] for i in ids])), "t": float(res.statistic),
                    "p": float(res.pvalue), "n": len(ids),
                    "share_residual_better": float(np.mean([a[i] < b[i] for i in ids]))}
    summary[f"paired_tests_{held}"] = tests

    with open(os.path.join(args.out_dir, "per_case.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "site", "hour", "method", "eddy_share"] + keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(per_case)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    lines = ["| site | subset | method | n | vector RMSE (m/s) | angle (deg) | CRPS (m/s) | cov90 raw | cov90 cal | SSR |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v, n=4: "-" if v is None else f"{v:.{n}f}"
    for g in summary["groups"]:
        lines.append(f"| {g['site']} | {g['subset']} | {g['method']} | {g['n']} | {fmt(g['rmse_vector'])} | "
                     f"{fmt(g['angle'], 1)} | {fmt(g['crps'])} | {fmt(g['cov90_raw'], 3)} | "
                     f"{fmt(g['cov90_cal'], 3)} | {fmt(g['ssr'], 2)} |")
    with open(os.path.join(args.out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + f"\n\nPaired tests at {SITE_NAMES[held]}:\n```\n"
                 + json.dumps(tests, indent=1) + "\n```\n")
    print("\n".join(lines))
    print(json.dumps(tests, indent=1))
    print(f"done in {time.time() - t_start:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
