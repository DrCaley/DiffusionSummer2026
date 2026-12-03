"""
Experiment 02, post hoc diagnostic (2026-12-02): why the unseen-site gap is largest, and
calibration fails, at north passage and west edge. The questions, method and reading are in
this folder's README ("Post hoc diagnostic"); they were written before this was run.

Every fold's V-CNN must reproduce its per-case errors in per_case.csv before anything is
written, which checks the fields, paths and inputs end to end. Run it where the evaluation
ran (the GPU box): where a cell is equally far from two path cells, the Voronoi input takes
whichever one scipy's cKDTree returns, and that differs between scipy versions. On the laptop
(scipy 1.17.1, box 1.18.1) 4-30 cells per case differ, which moves per-case V-CNN errors by up
to 0.004 m/s and fails the check. Without fields.npy the hours used are rebuilt from the
source .mat exactly as data/build_full_island_dataset.py writes them (NaN -> 0, land = 0,
axes component x east-west x north-south; per-case speeds match the box's within 5e-7 m/s).

    python experiments/exp02_other_folds/diagnose.py              # on the box
"""

import argparse
import csv
import json
import os
import sys
import time

import h5py
import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, "..", ".."))
for _p in (_root, os.path.join(_root, "common"), os.path.join(_root, "baselines"),
           os.path.join(_root, "corrdiff")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from train_vcnn_residual import load_vcnn, vcnn_mean
from window_dataset import FullIsland, make_sample

FOLDS = ("ramhead", "north_passage", "east_bays", "west_edge")   # fold name = its held-out site
NAMES = {"ramhead": "Ram Head", "north_passage": "north passage", "east_bays": "east bays",
         "west_edge": "west edge"}
VCNN_CKPT = {"ramhead": "Models/exp01/vcnn/vcnn_best.pt",
             **{f: f"Models/exp02/{f}/vcnn/vcnn_best.pt" for f in FOLDS[1:]}}
BIN = 0.0005             # m/s, training speed histogram resolution
SMAX = 4.0               # m/s, histogram ceiling (checked)
MIN_BAND = 0.01          # item 4: a band with under 1% of a site's test cells is not reported
RMSE_TOL = 5e-4          # m/s, V-CNN per-case error vs per_case.csv (box GPU vs laptop CPU)


class MatFields:
    """fields.npy stand-in read from the source .mat, as the builder writes fields.npy."""

    def __init__(self, path: str, land_xy: np.ndarray):
        self.f = h5py.File(path, "r")
        self.land_rc = land_xy.T                       # the file's (north-south, east-west)
        self.shape = (self.f["us"].shape[0], 2) + land_xy.shape
        self._cache = {}

    def _read(self, a: int, b: int) -> np.ndarray:
        u = np.nan_to_num(self.f["us"][a:b].astype(np.float32))
        v = np.nan_to_num(self.f["vs"][a:b].astype(np.float32))
        u[:, self.land_rc] = 0.0
        v[:, self.land_rc] = 0.0
        return np.stack([u.transpose(0, 2, 1), v.transpose(0, 2, 1)], axis=1)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        t, rest = key[0], key[1:]
        if isinstance(t, slice):
            a, b, step = t.indices(self.shape[0])
            assert step == 1
            return self._read(a, b)[(slice(None),) + rest]
        t = int(t)
        if t not in self._cache:
            if len(self._cache) >= 8:
                self._cache.clear()
            self._cache[t] = self._read(t, t + 1)[0]
        return self._cache[t][rest]


def coverage(corners: np.ndarray, nx: int, ny: int, wx: int, wy: int) -> np.ndarray:
    """(nx, ny) int: how many of the corners' windows contain each cell."""
    d = np.zeros((nx + 1, ny + 1), np.int64)
    x0, y0 = corners[:, 0].astype(int), corners[:, 1].astype(int)
    for dx, dy, s in ((0, 0, 1), (wx, 0, -1), (0, wy, -1), (wx, wy, 1)):
        np.add.at(d, (x0 + dx, y0 + dy), s)
    return d.cumsum(0).cumsum(1)[:nx, :ny]


def hq(hist: np.ndarray, p: float) -> float:
    """Upper edge (m/s) of the histogram bin that holds weighted quantile p."""
    c = np.cumsum(hist)
    return float((np.searchsorted(c, p * c[-1]) + 1) * BIN)


def training_speed_histograms(isl, weights: dict, chunk: int = 256):
    """Weighted speed histograms over every training hour; weights {name: (n_ocean,)}."""
    nb = int(round(SMAX / BIN))
    hist = {k: np.zeros(nb) for k in weights}
    train = isl.label == 0
    n_used = 0
    for a in range(0, len(train), chunk):
        b = min(len(train), a + chunk)
        sel = np.flatnonzero(train[a:b])
        if not len(sel):
            continue
        blk = np.asarray(isl.fields[a:b], dtype=np.float64)[sel]       # (B, 2, nx, ny)
        spd = np.sqrt(blk[:, 0] ** 2 + blk[:, 1] ** 2)[:, isl.ocean]   # (B, n_ocean)
        idx = (spd / BIN).astype(np.int64)
        assert idx.max() < nb, f"speed {spd.max():.3f} m/s above the histogram ceiling"
        for k, w in weights.items():
            hist[k] += np.bincount(idx.ravel(), weights=np.broadcast_to(w, idx.shape).ravel(),
                                   minlength=nb)
        n_used += len(sel)
        print(f"\r  training speeds: hour {b}/{len(train)}", end="", flush=True)
    print()
    return hist, n_used


def read_per_case(path: str, method: str) -> dict:
    with open(path) as fh:
        return {int(r["case"]): r for r in csv.DictReader(fh) if r["method"] == method}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Datasets/full_island")
    p.add_argument("--mat", default="Datasets/full_datasets/full_dataset.mat",
                   help="source file, used when --data has no fields.npy")
    p.add_argument("--results", default="results/exp02")
    p.add_argument("--out_dir", default="results/exp02/diagnostic")
    args = p.parse_args()
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    isl = FullIsland(args.data)
    source = "fields.npy"
    if not os.path.exists(os.path.join(args.data, isl.meta["fields"]["file"])):
        isl._fields = MatFields(args.mat, isl.land)
        source = args.mat
    assert tuple(isl.fields.shape) == tuple(isl.meta["fields"]["shape"]), isl.fields.shape
    nx, ny = isl.ocean.shape
    test = isl.case_list("test")
    sites = list(dict.fromkeys(c["site"] for c in test))
    assert sites == list(FOLDS), sites

    # ---- per-case results of the run (VCNN-Residual and V-CNN) ---------------------------
    res = {f: read_per_case(os.path.join(args.results, f, "per_case.csv"), "vcnn_residual")
           for f in FOLDS}
    vcr = {f: read_per_case(os.path.join(args.results, f, "per_case.csv"), "vcnn") for f in FOLDS}
    for f in FOLDS:
        assert sorted(res[f]) == sorted(vcr[f]) == [c["id"] for c in test], f

    # ---- 1. training coverage ------------------------------------------------------------
    cov = {"all_allowed": coverage(isl._win["allowed"], nx, ny, isl.wx, isl.wy)}
    for f in FOLDS:
        corners = isl.corners(f)
        cov[f] = coverage(corners, nx, ny, isl.wx, isl.wy)
        assert cov[f].sum() == len(corners) * isl.wx * isl.wy
        x0, y0 = (int(v) for v in (isl.meta["test_sites"][f]["x0"], isl.meta["test_sites"][f]["y0"]))
        b = int(isl.meta["buffer"])
        assert cov[f][max(0, x0 - b):x0 + isl.wx + b, max(0, y0 - b):y0 + isl.wy + b].sum() == 0
    weights = {k: c[isl.ocean].astype(np.float64) for k, c in cov.items()}
    hist, n_train_hours = training_speed_histograms(isl, weights)
    assert n_train_hours == isl.meta["time"]["counts"]["train"]
    q = {}
    for k, h in hist.items():
        q[k] = {"p50": hq(h, 0.5), "p90": hq(h, 0.9), "p99": hq(h, 0.99), "p999": hq(h, 0.999),
                "max": float((np.flatnonzero(h)[-1] + 1) * BIN),
                "ocean_cells_covered": int((cov[k][isl.ocean] > 0).sum())}
    np.savez(os.path.join(args.out_dir, "training_speed_hist.npz"), bin=BIN,
             **{k: h for k, h in hist.items()})

    # test-hour speeds at each site, straight from the fields (m/s)
    site_cells = {s: [] for s in FOLDS}
    case_speed = {}
    for c in test:
        raw = np.asarray(isl.fields[c["hour"], :, c["x0"]:c["x0"] + isl.wx, c["y0"]:c["y0"] + isl.wy],
                         dtype=np.float64)
        oc = isl.ocean[c["x0"]:c["x0"] + isl.wx, c["y0"]:c["y0"] + isl.wy]
        spd = np.sqrt(raw[0] ** 2 + raw[1] ** 2)[oc]
        site_cells[c["site"]].append(spd)
        case_speed[c["id"]] = float(np.sqrt((spd ** 2).mean()))
    q1 = {}
    for s in FOLDS:
        sp = np.concatenate(site_cells[s])
        q1[s] = {"test_p50": float(np.quantile(sp, 0.5)), "test_p90": float(np.quantile(sp, 0.9)),
                 "test_p99": float(np.quantile(sp, 0.99)), "n_cells": int(sp.size),
                 "above_p99": {f: float((sp > q[f]["p99"]).mean()) for f in FOLDS},
                 "above_p999": {f: float((sp > q[f]["p999"]).mean()) for f in FOLDS}}

    # ---- 3 and 4. every fold's V-CNN on the 800 test cases (CPU) --------------------------
    samples = [make_sample(isl, c["hour"], c["x0"], c["y0"], c["n_steps"], c["path_seed"])
               for c in test]
    vin = torch.from_numpy(np.stack([s["vin5"] for s in samples]))
    ocn = torch.from_numpy(np.stack([s["ocean"] for s in samples]))
    tgt = np.stack([s["target"] for s in samples]).astype(np.float64) * isl.data_std
    ocb = ocn[:, 0].numpy() > 0.5                                    # before moving to device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vin, ocn = vin.to(device), ocn.to(device)
    rows, max_diff = [], {}
    for f in FOLDS:
        net, ck = load_vcnn(VCNN_CKPT[f], isl, f, device)
        pred = np.concatenate([vcnn_mean(net, vin[i:i + 50], ocn[i:i + 50]).cpu().numpy()
                               for i in range(0, len(samples), 50)]).astype(np.float64) * isl.data_std
        diffs = []
        for i, c in enumerate(test):
            o = ocb[i]
            pr, tr = pred[i][:, o], tgt[i][:, o]                     # (2, n) m/s
            e2, t2 = ((pr - tr) ** 2).sum(0), (tr ** 2).sum(0)
            above = np.sqrt(t2) > q[c["site"]]["p99"]               # the unseen fold's p99
            r = {"fold": f, "case": c["id"], "site": c["site"], "hour": c["hour"],
                 "rms_speed": case_speed[c["id"]], "rmse_vector": float(np.sqrt(e2.mean())),
                 "rmse_vector_eval": float(vcr[f][c["id"]]["rmse_vector"]),
                 "speed_ratio": float(np.sqrt((pr ** 2).sum(0).mean() / t2.mean())),
                 "slope": float((pr * tr).sum() / t2.sum()),
                 "se_le": float(e2[~above].sum()), "n_le": int((~above).sum()),
                 "se_gt": float(e2[above].sum()), "n_gt": int(above.sum())}
            diffs.append(abs(r["rmse_vector"] - r["rmse_vector_eval"]))
            rows.append(r)
        max_diff[f] = float(max(diffs))
        print(f"  V-CNN {f}: epoch {ck['epoch']}, max |RMSE - per_case.csv| {max_diff[f]:.2e} m/s")
        if max_diff[f] > RMSE_TOL:
            raise SystemExit(f"{f}: V-CNN does not reproduce per_case.csv ({max_diff[f]:.2e} m/s)")

    def by(f, s, key):
        return np.array([r[key] for r in rows if r["fold"] == f and r["site"] == s])

    q3, q4 = {}, {}
    for s in FOLDS:
        others = [f for f in FOLDS if f != s]
        q3[s] = {k: {"unseen": float(by(s, s, k).mean()),
                     "seen": float(np.mean([by(f, s, k).mean() for f in others]))}
                 for k in ("rmse_vector", "speed_ratio", "slope")}
        n_le, n_gt = by(s, s, "n_le").sum(), by(s, s, "n_gt").sum()
        band = {}
        for name, se, n in (("le", "se_le", n_le), ("gt", "se_gt", n_gt)):
            frac = float(n / (n_le + n_gt))
            if frac < MIN_BAND:
                band[name] = {"cell_share": frac, "reported": False}
                continue
            rm = {f: float(np.sqrt(by(f, s, se).sum() / n)) for f in FOLDS}
            unseen, seen = rm[s], float(np.mean([rm[f] for f in others]))
            band[name] = {"cell_share": frac, "reported": True, "unseen": unseen, "seen": seen,
                          "ratio": unseen / seen}
        se_u = by(s, s, "se_gt").sum() + by(s, s, "se_le").sum()
        q4[s] = {"threshold": q[s]["p99"], "bands": band,
                 "unseen_sq_error_share_above": float(by(s, s, "se_gt").sum() / se_u)}

    # ---- 2 and 5. VCNN-Residual per case: gap by speed third, spread ----------------------
    q2, q5 = {}, {}
    for s in FOLDS:
        others = [f for f in FOLDS if f != s]
        ids = np.array([c["id"] for c in test if c["site"] == s])
        spd = np.array([case_speed[i] for i in ids])
        val = lambda f, key: np.array([float(res[f][i][key]) for i in ids])
        thirds = np.array_split(np.argsort(spd, kind="stable"), 3)
        q2[s] = []
        for name, sel in zip(("slowest", "middle", "fastest"), thirds):
            un = val(s, "rmse_vector")[sel]
            se = np.mean([val(f, "rmse_vector")[sel] for f in others], axis=0)
            cu = val(s, "cov90_cal")[sel]
            cs = np.mean([val(f, "cov90_cal")[sel] for f in others], axis=0)
            q2[s].append({"third": name, "n": int(len(sel)), "speed_min": float(spd[sel].min()),
                          "speed_max": float(spd[sel].max()), "unseen": float(un.mean()),
                          "seen": float(se.mean()), "relative_gap": float((un - se).mean() / se.mean()),
                          "cov_unseen": float(cu.mean()), "cov_seen": float(cs.mean())})
        spread = {f: val(f, "ssr") * val(f, "rmse_component") for f in FOLDS}
        err = {f: val(f, "rmse_component") for f in FOLDS}
        ssr = {f: val(f, "ssr") for f in FOLDS}
        q5[s] = {"spread_unseen": float(spread[s].mean()),
                 "spread_seen": float(np.mean([spread[f].mean() for f in others])),
                 "error_unseen": float(err[s].mean()),
                 "error_seen": float(np.mean([err[f].mean() for f in others])),
                 "ssr_unseen": float(ssr[s].mean()),
                 "ssr_seen": float(np.mean([ssr[f].mean() for f in others]))}
        q5[s]["spread_ratio"] = q5[s]["spread_unseen"] / q5[s]["spread_seen"]
        q5[s]["error_ratio"] = q5[s]["error_unseen"] / q5[s]["error_seen"]

    # ---- outputs --------------------------------------------------------------------------
    import scipy
    out = {"dataset_id": isl.dataset_id, "val_cases_id": isl.val_cases_id, "fields_from": source,
           "n_train_hours": n_train_hours, "histogram_bin": BIN, "device": device,
           "versions": {"scipy": scipy.__version__, "numpy": np.__version__, "torch": torch.__version__},
           "checks": {"vcnn_max_abs_rmse_diff_vs_per_case_csv": max_diff, "tolerance": RMSE_TOL},
           "q1_training_quantiles": q, "q1_sites": q1, "q2_gap_by_speed_third": q2,
           "q3_vcnn_scale": q3, "q4_error_by_band": q4, "q5_spread": q5,
           "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out_dir, "diagnostic.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(args.out_dir, "vcnn_per_case.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    pct = lambda v: f"{100 * v:.1f}%"
    L = [f"# Experiment 02 post hoc diagnostic", "",
         f"dataset {isl.dataset_id}, validation cases {isl.val_cases_id}, fields from {source}; "
         f"{n_train_hours} training hours; V-CNN on {device}, scipy {scipy.__version__}, numpy "
         f"{np.__version__}, torch {torch.__version__}. V-CNN max |per-case RMSE - per_case.csv|: "
         + ", ".join(f"{NAMES[f]} {max_diff[f]:.1e}" for f in FOLDS) + " m/s.", "",
         "## 1. Training speeds (m/s; cells weighted by window coverage, all training hours)", "",
         "| training set | p50 | p90 | p99 | p99.9 | max | ocean cells covered |", "|---|---|---|---|---|---|---|"]
    for k in ("all_allowed",) + FOLDS:
        lab = "no site held out" if k == "all_allowed" else f"{NAMES[k]} fold"
        v = q[k]
        L.append(f"| {lab} | {v['p50']:.3f} | {v['p90']:.3f} | {v['p99']:.3f} | {v['p999']:.3f} | "
                 f"{v['max']:.3f} | {v['ocean_cells_covered']} |")
    L += ["", "| site | test p50 / p90 / p99 (m/s) | above unseen fold's p99 | above seen folds' p99, "
          "mean (range) | above unseen fold's p99.9 | above seen folds' p99.9, mean (range) |",
          "|---|---|---|---|---|---|"]
    for s in FOLDS:
        v = q1[s]
        oth = [f for f in FOLDS if f != s]
        a99, a999 = [v["above_p99"][f] for f in oth], [v["above_p999"][f] for f in oth]
        L.append(f"| {NAMES[s]} | {v['test_p50']:.3f} / {v['test_p90']:.3f} / {v['test_p99']:.3f} | "
                 f"{pct(v['above_p99'][s])} | {pct(np.mean(a99))} ({pct(min(a99))}-{pct(max(a99))}) | "
                 f"{pct(v['above_p999'][s])} | {pct(np.mean(a999))} ({pct(min(a999))}-{pct(max(a999))}) |")
    L += ["", "## 2. VCNN-Residual gap by speed third (vector RMSE, m/s)", "",
          "| site | third | n | RMS speed (m/s) | unseen | seen | relative gap | cal. coverage unseen / seen |",
          "|---|---|---|---|---|---|---|---|"]
    for s in FOLDS:
        for t in q2[s]:
            L.append(f"| {NAMES[s]} | {t['third']} | {t['n']} | {t['speed_min']:.3f}-{t['speed_max']:.3f} | "
                     f"{t['unseen']:.4f} | {t['seen']:.4f} | {100 * t['relative_gap']:+.1f}% | "
                     f"{t['cov_unseen']:.3f} / {t['cov_seen']:.3f} |")
    L += ["", "## 3. V-CNN scale, mean over the 200 test hours (unseen / seen)", "",
          "| site | vector RMSE (m/s) | predicted / true RMS speed | slope |", "|---|---|---|---|"]
    for s in FOLDS:
        v = q3[s]
        L.append(f"| {NAMES[s]} | {v['rmse_vector']['unseen']:.4f} / {v['rmse_vector']['seen']:.4f} | "
                 f"{v['speed_ratio']['unseen']:.3f} / {v['speed_ratio']['seen']:.3f} | "
                 f"{v['slope']['unseen']:.3f} / {v['slope']['seen']:.3f} |")
    L += ["", "## 4. V-CNN error at or below / above the unseen fold's training p99 "
          "(vector RMSE pooled over cells, m/s)", "",
          "| site | threshold | cells above | at or below: unseen / seen (ratio) | above: unseen / seen (ratio) "
          "| unseen squared error above |", "|---|---|---|---|---|---|"]
    for s in FOLDS:
        v = q4[s]
        cell = lambda b: (f"{b['unseen']:.4f} / {b['seen']:.4f} ({b['ratio']:.2f})" if b["reported"]
                          else f"not reported ({pct(b['cell_share'])} of cells)")
        L.append(f"| {NAMES[s]} | {v['threshold']:.3f} | {pct(v['bands']['gt']['cell_share'])} | "
                 f"{cell(v['bands']['le'])} | {cell(v['bands']['gt'])} | {pct(v['unseen_sq_error_share_above'])} |")
    L += ["", "## 5. VCNN-Residual calibrated spread vs error (component RMS, m/s)", "",
          "| site | spread unseen / seen | error unseen / seen | spread ratio | error ratio | SSR unseen / seen |",
          "|---|---|---|---|---|---|"]
    for s in FOLDS:
        v = q5[s]
        L.append(f"| {NAMES[s]} | {v['spread_unseen']:.4f} / {v['spread_seen']:.4f} | "
                 f"{v['error_unseen']:.4f} / {v['error_seen']:.4f} | {v['spread_ratio']:.2f} | "
                 f"{v['error_ratio']:.2f} | {v['ssr_unseen']:.2f} / {v['ssr_seen']:.2f} |")
    with open(os.path.join(args.out_dir, "diagnostic.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
