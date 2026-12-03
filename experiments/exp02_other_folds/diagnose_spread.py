"""
Experiment 02, follow-up 2 (2026-12-02): where west edge loses coverage. Questions P1-P4 and
their reading are in this folder's README ("Follow-up 2"); they were written before this was
run.

Re-samples VCNN-Residual exactly as corrdiff/eval_windows.py did (V-CNN mean one case at a
time, 20 draws x 50 DDIM steps, draw seed = case index, the fold's conformal factor from its
summary.json) for the test cases at west edge and Ram Head under every fold, and checks the
per-case metrics against per_case.csv before anything is written. Run it on the GPU box (the
V-CNN's Voronoi inputs depend on the scipy version, see diagnose.py) with DDPMLibrary on the
path:

    PYTHONPATH=<DDPMLibrary>/src python experiments/exp02_other_folds/diagnose_spread.py

Saves ens.npy: float32 (fold, case, [ensemble mean, raw ensemble sd], component, east-west,
north-south) in data_std units, folds in FOLDS order, cases as listed in spread.json.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagnose import FOLDS, NAMES, VCNN_CKPT, MIN_BAND, MatFields, read_per_case
from eval_windows import load_residual, metrics, Z90                 # needs DDPMLibrary/src
from train_corrdiff import VDiffusion, ddim_sample_residual
from train_vcnn_residual import load_vcnn, vcnn_mean
from window_dataset import FullIsland, make_sample

SITES = ("west_edge", "ramhead")
RES_CKPT = {"ramhead": "Models/exp01/residual/residual_last.pt",
            **{f: f"Models/exp02/{f}/residual/residual_last.pt" for f in FOLDS[1:]}}
N_DRAWS, STEPS = 20, 50
BIG = 10 ** 6
GROUPS = {"path": ((0, 1), (1, 5), (5, 10), (10, 20), (20, BIG)),       # cells
          "edge": ((0, 10), (10, 20), (20, 40), (40, BIG)),              # cells
          "speed": ((0.0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, np.inf)),  # m/s, true cell speed
          "component": ("u", "v")}
TOL = {"rmse_vector": 1e-5, "crps": 1e-5, "cov90_cal": 2e-3, "ssr": 1e-3}   # vs per_case.csv
# accumulator fields per group
N, COV, SIG2, E2, NCELL, T2, M2 = range(7)


def label(g, b):
    if g == "component":
        return {"u": "u (east-west)", "v": "v (north-south)"}[b]
    lo, hi = b
    if g == "speed":
        return f"above {lo:.1f}" if np.isinf(hi) else f"{lo:.1f}-{hi:.1f}"
    return f"{lo}+" if hi >= BIG else (f"{lo}" if hi == lo + 1 else f"{lo}-{hi - 1}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Datasets/full_island")
    p.add_argument("--mat", default="Datasets/full_datasets/full_dataset.mat")
    p.add_argument("--results", default="results/exp02")
    p.add_argument("--out_dir", default="results/exp02/diagnostic/spread")
    p.add_argument("--smoke", action="store_true",
                   help="code-path check only: 3 cases per site, 2 draws x 4 steps, checks reported "
                        "but not enforced; the outputs are not results")
    args = p.parse_args()
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    isl = FullIsland(args.data)
    source = "fields.npy"
    if not os.path.exists(os.path.join(args.data, isl.meta["fields"]["file"])):
        isl._fields = MatFields(args.mat, isl.land)
        source = args.mat
    nx, ny = isl.ocean.shape
    cases = [c for c in isl.case_list("test") if c["site"] in SITES]
    if args.smoke:
        cases = [c for s in SITES for c in [c for c in cases if c["site"] == s][:3]]
    n_draws, steps = (2, 4) if args.smoke else (N_DRAWS, STEPS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = [make_sample(isl, c["hour"], c["x0"], c["y0"], c["n_steps"], c["path_seed"]) for c in cases]
    pc = {f: read_per_case(os.path.join(args.results, f, "per_case.csv"), "vcnn_residual") for f in FOLDS}
    kcal = {f: json.load(open(os.path.join(args.results, f, "summary.json")))["conformal"]["vcnn_residual"]
            for f in FOLDS}

    # ---- re-sample, exactly as the evaluation ------------------------------------------------
    ENS = np.zeros((len(FOLDS), len(cases), 2, 2, isl.wx, isl.wy), np.float32)
    chk = {}
    for k, f in enumerate(FOLDS):
        vcnn, vck = load_vcnn(VCNN_CKPT[f], isl, f, device)
        net, rck = load_residual(RES_CKPT[f], isl, f, device)
        if rck["vcnn_epoch"] != vck["epoch"] or os.path.abspath(rck["vcnn_ckpt"]) != os.path.abspath(VCNN_CKPT[f]):
            raise SystemExit(f"{f}: residual model was trained against a different V-CNN checkpoint")
        diff = VDiffusion(T=rck["args"]["T"], device=device)
        worst = dict.fromkeys(TOL, 0.0)
        for i, (c, s) in enumerate(zip(cases, samples)):
            oc_np = s["ocean"][0] > 0.5
            vin = torch.from_numpy(s["vin5"])[None].to(device)
            ocd = torch.from_numpy(s["ocean"])[None].to(device)
            mean = vcnn_mean(vcnn, vin, ocd)
            cond = torch.cat([torch.from_numpy(s["obs4"])[None].to(device), mean], dim=1)
            res = ddim_sample_residual(net, cond, torch.from_numpy(oc_np), diff, device,
                                       n_draws=n_draws, steps=steps, seed=int(c["id"]))
            draws = (mean + res).cpu().numpy()
            em, es = draws.mean(0), draws.std(0)
            ENS[k, i, 0], ENS[k, i, 1] = em, es
            m = metrics(em, es, kcal[f], s["target"], oc_np, isl.data_std)
            for key in TOL:
                worst[key] = max(worst[key], abs(m[key] - float(pc[f][c["id"]][key])))
            if (i + 1) % 50 == 0:
                print(f"  {f}: {i + 1}/{len(cases)} sampled ({time.time() - t0:.0f}s)", flush=True)
        chk[f] = worst
        print(f"  {f}: max |diff| vs per_case.csv " + ", ".join(f"{a} {b:.1e}" for a, b in worst.items()), flush=True)
        if not args.smoke and any(worst[a] > TOL[a] for a in TOL):
            raise SystemExit(f"{f}: re-sampling does not reproduce per_case.csv")
    np.save(os.path.join(args.out_dir, "ens.npy"), ENS)

    # ---- per-cell groups -----------------------------------------------------------------------
    sk = {s: j for j, s in enumerate(SITES)}
    acc = {g: np.zeros((len(SITES), len(FOLDS), len(b), 7)) for g, b in GROUPS.items()}
    xs, ys = np.arange(isl.wx)[:, None], np.arange(isl.wy)[None, :]
    for i, (c, s) in enumerate(zip(cases, samples)):
        o, j = s["ocean"][0] > 0.5, sk[c["site"]]
        gx, gy = c["x0"] + xs, c["y0"] + ys
        key = {"path": distance_transform_edt(s["obs4"][2] < 0.5),
               "edge": np.minimum(np.minimum(gx, nx - 1 - gx), np.minimum(gy, ny - 1 - gy)),
               "speed": np.sqrt((s["target"].astype(np.float64) ** 2).sum(0)) * isl.data_std}
        t = s["target"].astype(np.float64)[:, o] * isl.data_std                 # (2, n) m/s
        for k, f in enumerate(FOLDS):
            em = ENS[k, i, 0].astype(np.float64)[:, o] * isl.data_std
            sd = ENS[k, i, 1].astype(np.float64)[:, o] * isl.data_std * kcal[f]  # calibrated sigma
            e = em - t
            cov = np.abs(e) <= Z90 * np.maximum(sd, 1e-12)                      # as metrics.coverage
            t2, m2 = (t ** 2).sum(0), (em ** 2).sum(0)
            for g, bands in GROUPS.items():
                if g == "component":
                    for b in range(2):
                        acc[g][j, k, b] += (o.sum(), cov[b].sum(), (sd[b] ** 2).sum(), (e[b] ** 2).sum(),
                                            o.sum(), t2.sum(), m2.sum())
                    continue
                kv = key[g][o]
                for b, (lo, hi) in enumerate(bands):
                    sel = (kv >= lo) & (kv < hi)
                    acc[g][j, k, b] += (2 * sel.sum(), cov[:, sel].sum(), (sd[:, sel] ** 2).sum(),
                                        (e[:, sel] ** 2).sum(), sel.sum(), t2[sel].sum(), m2[sel].sum())

    out_groups = {}
    for g, bands in GROUPS.items():
        out_groups[g] = {}
        for s in SITES:
            j, u = sk[s], FOLDS.index(s)
            seen = [FOLDS.index(f) for f in FOLDS if f != s]
            A = acc[g][j]                                                          # (fold, band, 7)
            cov_tot = A[:, :, COV].sum(1) / A[:, :, N].sum(1)                      # per fold
            gap = cov_tot[seen].mean() - cov_tot[u]
            rows = []
            for b in range(len(bands)):
                n_share = A[0, b, N] / A[0, :, N].sum()
                row = {"group": label(g, bands[b]), "cell_share": float(n_share),
                       "reported": bool(n_share >= MIN_BAND)}
                if A[0, b, N] > 0:
                    cv = A[:, b, COV] / A[:, b, N]
                    sp, er = np.sqrt(A[:, b, SIG2] / A[:, b, N]), np.sqrt(A[:, b, E2] / A[:, b, N])
                    ts, ms = np.sqrt(A[:, b, T2] / A[:, b, NCELL]), np.sqrt(A[:, b, M2] / A[:, b, NCELL])
                    row.update(cov_unseen=float(cv[u]), cov_seen=float(cv[seen].mean()),
                               spread_unseen=float(sp[u]), spread_seen=float(sp[seen].mean()),
                               error_unseen=float(er[u]), error_seen=float(er[seen].mean()),
                               ssr_unseen=float(sp[u] / er[u]), ssr_seen=float(np.mean(sp[seen] / er[seen])),
                               speed_true=float(ts[0]), speed_pred_unseen=float(ms[u]),
                               speed_pred_seen=float(ms[seen].mean()),
                               gap_share=float(n_share * (cv[seen].mean() - cv[u]) / gap))
                rows.append(row)
            out_groups[g][s] = {"coverage_unseen": float(cov_tot[u]), "coverage_seen": float(cov_tot[seen].mean()),
                                "rows": rows}

    import scipy
    out = {"dataset_id": isl.dataset_id, "fields_from": source, "smoke": args.smoke, "device": device,
           "versions": {"scipy": scipy.__version__, "numpy": np.__version__, "torch": torch.__version__},
           "n_draws": n_draws, "steps": steps, "conformal": kcal,
           "cases": [int(c["id"]) for c in cases], "checks_vs_per_case_csv": chk, "tolerances": TOL,
           "groups": out_groups, "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out_dir, "spread.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    titles = {"path": "P1. Distance to the nearest path cell (cells)",
              "edge": "P2. Distance to the nearest domain edge (cells)",
              "speed": "P3. True cell speed (m/s)", "component": "P4. Component"}
    L = ["# Experiment 02 follow-up 2: where west edge loses coverage"
         + (" (SMOKE RUN: not results)" if args.smoke else ""), "",
         f"VCNN-Residual re-sampled ({n_draws} draws x {steps} steps) on {device}; max |diff| vs per_case.csv: "
         + "; ".join(f"{NAMES[f]} " + ", ".join(f"{a} {b:.1e}" for a, b in chk[f].items()) for f in FOLDS) + "."]
    for g in GROUPS:
        L += ["", f"## {titles[g]}", "",
              "| site | group | cells | coverage unseen / seen | spread unseen / seen (m/s) | error unseen / seen (m/s) "
              "| SSR unseen / seen | RMS speed: true, predicted unseen / seen | share of coverage gap |",
              "|---|---|---|---|---|---|---|---|---|"]
        for s in SITES:
            G = out_groups[g][s]
            L.append(f"| {NAMES[s]} | all | 100% | {G['coverage_unseen']:.3f} / {G['coverage_seen']:.3f} | | | | | 100% |")
            for r in G["rows"]:
                if r["cell_share"] == 0:
                    continue
                if not r["reported"]:
                    L.append(f"| {NAMES[s]} | {r['group']} | {100 * r['cell_share']:.1f}% | not reported | | | | | |")
                    continue
                L.append(f"| {NAMES[s]} | {r['group']} | {100 * r['cell_share']:.1f}% | "
                         f"{r['cov_unseen']:.3f} / {r['cov_seen']:.3f} | {r['spread_unseen']:.4f} / {r['spread_seen']:.4f} | "
                         f"{r['error_unseen']:.4f} / {r['error_seen']:.4f} | {r['ssr_unseen']:.2f} / {r['ssr_seen']:.2f} | "
                         f"{r['speed_true']:.3f}, {r['speed_pred_unseen']:.3f} / {r['speed_pred_seen']:.3f} | "
                         f"{100 * r['gap_share']:.0f}% |")
    with open(os.path.join(args.out_dir, "spread.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
