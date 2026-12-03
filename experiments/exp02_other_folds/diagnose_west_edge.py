"""
Experiment 02, follow-up to the post hoc diagnostic (2026-12-02): what makes west edge fail
when unseen. Questions W1-W4 and their reading are in this folder's README ("Follow-up: what
makes west edge fail"); they were written before this was run.

Run it on the GPU box, as diagnose.py: the V-CNN's Voronoi inputs depend on the scipy version
(see diagnose.py). Its V-CNN predictions must equal diagnose.py's per-case errors
(results/exp02/diagnostic/vcnn_per_case.csv) before anything is written. They are saved as
vcnn_pred.npy: float32 (fold, case, component, east-west, north-south), folds in FOLDS order,
cases in cases.json test order, units of data_std (multiply by data_std for m/s), land = 0.

    python experiments/exp02_other_folds/diagnose_west_edge.py
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import stats
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagnose import FOLDS, NAMES, VCNN_CKPT, RMSE_TOL, MIN_BAND, MatFields, coverage, read_per_case
from train_vcnn_residual import load_vcnn, vcnn_mean                  # paths set by diagnose
from window_dataset import FullIsland, make_sample

SPEED_BINS = (0.0, 0.1, 0.2, 0.3, 0.45, np.inf)                 # m/s, case RMS true speed (W1)
MIN_CASES = 20                                                   # W1: a site's bin needs this many
BIG = 10 ** 6
EDGE_BANDS = ((0, 10), (10, 20), (20, 40), (40, BIG))           # cells to the nearest domain edge
PATH_BANDS = ((0, 1), (1, 5), (5, 10), (10, 20), (20, BIG))     # cells to the nearest path cell
NEAR = ((0, 10), (10, 20))                                       # W3, cells from an edge
SECTORS = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")           # W4, 45 deg each, centred


def t_interval(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean() - h), float(d.mean() + h)


def sector(u, v):
    """Index into SECTORS of flow direction (u east, v north)."""
    ang = np.degrees(np.arctan2(v, u))
    return (np.floor(((ang + 22.5) % 360.0) / 45.0)).astype(np.int64) % len(SECTORS)


def band_label(lo, hi):
    return f"{lo}+" if hi >= BIG else (f"{lo}" if hi == lo + 1 else f"{lo}-{hi - 1}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Datasets/full_island")
    p.add_argument("--mat", default="Datasets/full_datasets/full_dataset.mat")
    p.add_argument("--results", default="results/exp02")
    p.add_argument("--diagnostic", default="results/exp02/diagnostic")
    p.add_argument("--out_dir", default="results/exp02/diagnostic/west_edge")
    p.add_argument("--smoke", action="store_true",
                   help="code-path check only (e.g. on the laptop): V-CNN checks reported but not "
                        "enforced, W4 over the first 512 hours; the outputs are not results")
    args = p.parse_args()
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    isl = FullIsland(args.data)
    source = "fields.npy"
    if not os.path.exists(os.path.join(args.data, isl.meta["fields"]["file"])):
        isl._fields = MatFields(args.mat, isl.land)
        source = args.mat
    nx, ny = isl.ocean.shape
    test = isl.case_list("test")
    assert list(dict.fromkeys(c["site"] for c in test)) == list(FOLDS)
    res = {f: read_per_case(os.path.join(args.results, f, "per_case.csv"), "vcnn_residual")
           for f in FOLDS}
    vcr = {f: read_per_case(os.path.join(args.results, f, "per_case.csv"), "vcnn") for f in FOLDS}
    with open(os.path.join(args.diagnostic, "vcnn_per_case.csv")) as fh:
        dg = {(r["fold"], int(r["case"])): r for r in csv.DictReader(fh)}
    site_k = {s: j for j, s in enumerate(FOLDS)}                # fold j holds out site j

    samples = [make_sample(isl, c["hour"], c["x0"], c["y0"], c["n_steps"], c["path_seed"])
               for c in test]
    tgt = np.stack([s["target"] for s in samples]).astype(np.float64) * isl.data_std   # m/s
    ocb = np.stack([s["ocean"][0] for s in samples]) > 0.5
    speed = {c["id"]: float(np.sqrt((tgt[i] ** 2).sum(0)[ocb[i]].mean())) for i, c in enumerate(test)}
    d = max(abs(speed[c["id"]] - float(dg[("ramhead", c["id"])]["rms_speed"])) for c in test)
    assert d < 1e-6, f"case speeds differ from the diagnostic's by {d:.2e} m/s"

    # ---- W1. matched speed (VCNN-Residual, per_case.csv) ----------------------------------
    w1 = {}
    for s in FOLDS:
        others = [f for f in FOLDS if f != s]
        w1[s] = []
        for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
            ids = [c["id"] for c in test if c["site"] == s and lo <= speed[c["id"]] < hi]
            row = {"bin": [lo, None if np.isinf(hi) else hi], "n": len(ids)}
            if len(ids) >= MIN_CASES:
                g = lambda f, k: np.array([float(res[f][i][k]) for i in ids])
                un, se = g(s, "rmse_vector"), np.mean([g(f, "rmse_vector") for f in others], axis=0)
                cu, cs = g(s, "cov90_cal"), np.mean([g(f, "cov90_cal") for f in others], axis=0)
                su, ss = g(s, "ssr"), np.mean([g(f, "ssr") for f in others], axis=0)
                glo, ghi = t_interval(un - se)
                row.update(unseen=float(un.mean()), seen=float(se.mean()),
                           rel_gap=float((un - se).mean() / se.mean()),
                           rel_gap_ci=[glo / float(se.mean()), ghi / float(se.mean())],
                           cov_unseen=float(cu.mean()), cov_seen=float(cs.mean()),
                           cov_diff=float((cu - cs).mean()), cov_diff_ci=list(t_interval(cu - cs)),
                           ssr_unseen=float(su.mean()), ssr_seen=float(ss.mean()))
            w1[s].append(row)

    # ---- W2. where in the window (every fold's V-CNN, as in diagnose.py) -----------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vin = torch.from_numpy(np.stack([s["vin5"] for s in samples])).to(device)
    ocn = torch.from_numpy(np.stack([s["ocean"] for s in samples])).to(device)
    P = np.zeros((len(FOLDS), len(test), 2, isl.wx, isl.wy), np.float32)
    chk = {}
    for k, f in enumerate(FOLDS):
        net, _ = load_vcnn(VCNN_CKPT[f], isl, f, device)
        P[k] = np.concatenate([vcnn_mean(net, vin[i:i + 50], ocn[i:i + 50]).cpu().numpy()
                               for i in range(0, len(test), 50)])
        pred = P[k].astype(np.float64) * isl.data_std
        rm = [float(np.sqrt(((pred[i][:, ocb[i]] - tgt[i][:, ocb[i]]) ** 2).sum(0).mean()))
              for i in range(len(test))]
        chk[f] = {"vs_diagnostic": max(abs(r - float(dg[(f, c["id"])]["rmse_vector"])) for r, c in zip(rm, test)),
                  "vs_per_case_csv": max(abs(r - float(vcr[f][c["id"]]["rmse_vector"])) for r, c in zip(rm, test))}
        print(f"  V-CNN {f}: max |RMSE diff| vs diagnostic {chk[f]['vs_diagnostic']:.1e}, "
              f"vs per_case.csv {chk[f]['vs_per_case_csv']:.1e} m/s", flush=True)
        if not args.smoke and (chk[f]["vs_diagnostic"] > 1e-6 or chk[f]["vs_per_case_csv"] > RMSE_TOL):
            raise SystemExit(f"{f}: V-CNN predictions do not reproduce the diagnostic")
    np.save(os.path.join(args.out_dir, "vcnn_pred.npy"), P)

    xs, ys = np.arange(isl.wx)[:, None], np.arange(isl.wy)[None, :]
    btypes = (("edge", EDGE_BANDS), ("path", PATH_BANDS))
    acc = {bt: np.zeros((len(FOLDS), len(FOLDS), len(bands), 4)) for bt, bands in btypes}
    for i, c in enumerate(test):
        o, j = ocb[i], site_k[c["site"]]
        gx, gy = c["x0"] + xs, c["y0"] + ys
        dist = {"edge": np.minimum(np.minimum(gx, nx - 1 - gx), np.minimum(gy, ny - 1 - gy)),
                "path": distance_transform_edt(samples[i]["obs4"][2] < 0.5)}
        t2 = (tgt[i] ** 2).sum(0)
        for k in range(len(FOLDS)):
            pr = P[k, i].astype(np.float64) * isl.data_std
            e2, p2 = ((pr - tgt[i]) ** 2).sum(0), (pr ** 2).sum(0)
            for bt, bands in btypes:
                for b, (lo, hi) in enumerate(bands):
                    m = o & (dist[bt] >= lo) & (dist[bt] < hi)
                    acc[bt][k, j, b] += (e2[m].sum(), t2[m].sum(), p2[m].sum(), m.sum())
    w2 = {}
    for bt, bands in btypes:
        w2[bt] = {}
        for s in FOLDS:
            j = site_k[s]
            oth = [site_k[f] for f in FOLDS if f != s]
            tot_n, tot_se = acc[bt][0, j, :, 3].sum(), acc[bt][j, j, :, 0].sum()
            rows = []
            for b, (lo, hi) in enumerate(bands):
                se, t2, p2, n = acc[bt][:, j, b].T                      # each over folds
                row = {"band": band_label(lo, hi), "cell_share": float(n[0] / tot_n),
                       "reported": bool(n[0] / tot_n >= MIN_BAND)}
                if row["reported"]:
                    rm, sp = np.sqrt(se / n), np.sqrt(p2 / t2)
                    row.update(unseen=float(rm[j]), seen=float(rm[oth].mean()),
                               ratio=float(rm[j] / rm[oth].mean()),
                               speed_unseen=float(sp[j]), speed_seen=float(sp[oth].mean()),
                               unseen_sq_error_share=float(se[j] / tot_se))
                rows.append(row)
            w2[bt][s] = rows

    # ---- W3. boundary in training ---------------------------------------------------------
    X = np.broadcast_to(np.arange(nx)[:, None], (nx, ny))
    Y = np.broadcast_to(np.arange(ny)[None, :], (nx, ny))
    d_west, d_any = X, np.minimum(np.minimum(X, nx - 1 - X), np.minimum(Y, ny - 1 - Y))
    sets = {"all_allowed": isl._win["allowed"], **{f: isl.corners(f) for f in FOLDS}}
    cov = {k: coverage(c, nx, ny, isl.wx, isl.wy) * isl.ocean for k, c in sets.items()}
    share = lambda w, dd: [float(w[(dd >= lo) & (dd < hi)].sum() / w.sum()) for lo, hi in NEAR]
    w3 = {k: {"west": share(cov[k], d_west), "any": share(cov[k], d_any),
              "windows_at_x0_0": int((sets[k][:, 0] == 0).sum())} for k in sets}
    ts = isl.meta["test_sites"]["west_edge"]
    win = np.zeros((nx, ny))
    win[ts["x0"]:ts["x0"] + isl.wx, ts["y0"]:ts["y0"] + isl.wy] = 1.0
    win *= isl.ocean
    w3["west_edge_window"] = {"west": share(win, d_west), "any": share(win, d_any)}

    # ---- W4. direction in training --------------------------------------------------------
    weights = {k: c[isl.ocean].astype(np.float64) for k, c in cov.items()}
    dirs = {k: np.zeros(len(SECTORS)) for k in weights}
    train = isl.label == 0
    n_hours = 512 if args.smoke else len(train)
    for a in range(0, n_hours, 256):
        b = min(n_hours, a + 256)
        sel = np.flatnonzero(train[a:b])
        if not len(sel):
            continue
        blk = np.asarray(isl.fields[a:b], dtype=np.float64)[sel]
        u, v = blk[:, 0][:, isl.ocean], blk[:, 1][:, isl.ocean]
        sec, ke = sector(u, v), u ** 2 + v ** 2
        for k, w in weights.items():
            dirs[k] += np.bincount(sec.ravel(), weights=(ke * w).ravel(), minlength=len(SECTORS))
        print(f"\r  training directions: hour {b}/{len(train)}", end="", flush=True)
    print()
    site_dirs = {s: np.zeros(len(SECTORS)) for s in FOLDS}
    for i, c in enumerate(test):
        u, v = tgt[i][0][ocb[i]], tgt[i][1][ocb[i]]
        site_dirs[c["site"]] += np.bincount(sector(u, v), weights=u ** 2 + v ** 2, minlength=len(SECTORS))
    norm = lambda h: h / h.sum()
    w4 = {"sectors": list(SECTORS),
          "training": {k: norm(h).tolist() for k, h in dirs.items()},
          "sites": {s: norm(h).tolist() for s, h in site_dirs.items()},
          "overlap": {s: {f: float(np.minimum(norm(site_dirs[s]), norm(dirs[f])).sum()) for f in FOLDS}
                      for s in FOLDS}}
    np.savez(os.path.join(args.out_dir, "training_direction_hist.npz"), **dirs)

    # ---- outputs --------------------------------------------------------------------------
    import scipy
    out = {"dataset_id": isl.dataset_id, "val_cases_id": isl.val_cases_id, "fields_from": source,
           "smoke": args.smoke, "device": device, "versions": {"scipy": scipy.__version__, "numpy": np.__version__,
                                          "torch": torch.__version__},
           "checks": {"vcnn_max_abs_rmse_diff": chk, "case_speed_vs_diagnostic": d},
           "w1_matched_speed": w1, "w2_where": w2, "w3_boundary_exposure": w3, "w4_direction": w4,
           "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out_dir, "west_edge.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    pct = lambda v: f"{100 * v:.1f}%"
    L = ["# Experiment 02 follow-up: what makes west edge fail"
         + (" (SMOKE RUN: not results)" if args.smoke else ""), "",
         f"dataset {isl.dataset_id}, fields from {source}; V-CNN on {device}, scipy {scipy.__version__}. "
         "V-CNN max |per-case RMSE - diagnostic|: "
         + ", ".join(f"{NAMES[f]} {chk[f]['vs_diagnostic']:.1e}" for f in FOLDS) + " m/s.", "",
         "## W1. Matched speed (VCNN-Residual; bins of case RMS true speed)", "",
         "| site | speed (m/s) | n | vector RMSE unseen / seen (m/s) | relative gap (95% CI) | "
         "cal. coverage unseen / seen | coverage difference (95% CI) | SSR unseen / seen |",
         "|---|---|---|---|---|---|---|---|"]
    for s in FOLDS:
        for r in w1[s]:
            lo, hi = r["bin"]
            lab = f"{lo:.2f}-{hi:.2f}" if hi is not None else f"above {lo:.2f}"
            if "unseen" not in r:
                L.append(f"| {NAMES[s]} | {lab} | {r['n']} | - | - | - | - | - |")
                continue
            L.append(f"| {NAMES[s]} | {lab} | {r['n']} | {r['unseen']:.4f} / {r['seen']:.4f} | "
                     f"{100 * r['rel_gap']:+.0f}% ({100 * r['rel_gap_ci'][0]:+.0f} to {100 * r['rel_gap_ci'][1]:+.0f}) | "
                     f"{r['cov_unseen']:.3f} / {r['cov_seen']:.3f} | {r['cov_diff']:+.3f} "
                     f"({r['cov_diff_ci'][0]:+.3f} to {r['cov_diff_ci'][1]:+.3f}) | "
                     f"{r['ssr_unseen']:.2f} / {r['ssr_seen']:.2f} |")
    for bt, title in (("edge", "distance to the nearest domain edge"), ("path", "distance to the nearest path cell")):
        L += ["", f"## W2. V-CNN by {title} (cells; pooled over cells)", "",
              "| site | band | cells | vector RMSE unseen / seen (m/s) | ratio | predicted / true RMS speed, "
              "unseen / seen | share of unseen squared error |", "|---|---|---|---|---|---|---|"]
        for s in FOLDS:
            for r in w2[bt][s]:
                if r["cell_share"] == 0:
                    continue
                if not r["reported"]:
                    L.append(f"| {NAMES[s]} | {r['band']} | {pct(r['cell_share'])} | not reported | | | |")
                    continue
                L.append(f"| {NAMES[s]} | {r['band']} | {pct(r['cell_share'])} | {r['unseen']:.4f} / {r['seen']:.4f} | "
                         f"{r['ratio']:.2f} | {r['speed_unseen']:.3f} / {r['speed_seen']:.3f} | "
                         f"{pct(r['unseen_sq_error_share'])} |")
    L += ["", "## W3. Training exposure near the domain edges (ocean cells weighted by window coverage)", "",
          "| set | western edge 0-9 | western edge 10-19 | any edge 0-9 | any edge 10-19 | windows with x0 = 0 |",
          "|---|---|---|---|---|---|"]
    for k in ("all_allowed",) + FOLDS + ("west_edge_window",):
        v = w3[k]
        lab = {"all_allowed": "no site held out", "west_edge_window": "west edge window (test)"}.get(k, f"{NAMES.get(k, k)} fold")
        L.append(f"| {lab} | {pct(v['west'][0])} | {pct(v['west'][1])} | {pct(v['any'][0])} | "
                 f"{pct(v['any'][1])} | {v.get('windows_at_x0_0', '-')} |")
    L += ["", "## W4. Kinetic-energy-weighted flow direction", "",
          "| set | " + " | ".join(SECTORS) + " |", "|---|" + "---|" * len(SECTORS)]
    for k in ("all_allowed",) + FOLDS:
        lab = "no site held out (training)" if k == "all_allowed" else f"{NAMES[k]} fold (training)"
        L.append(f"| {lab} | " + " | ".join(f"{100 * x:.0f}" for x in w4["training"][k]) + " |")
    for s in FOLDS:
        L.append(f"| {NAMES[s]} (test) | " + " | ".join(f"{100 * x:.0f}" for x in w4["sites"][s]) + " |")
    L += ["", "| site | overlap with unseen fold | overlap with seen folds, mean (range) |", "|---|---|---|"]
    for s in FOLDS:
        ov = w4["overlap"][s]
        oth = [ov[f] for f in FOLDS if f != s]
        L.append(f"| {NAMES[s]} | {ov[s]:.3f} | {np.mean(oth):.3f} ({min(oth):.3f}-{max(oth):.3f}) |")
    with open(os.path.join(args.out_dir, "west_edge.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
