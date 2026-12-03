"""
Experiment 02 cross-fold analysis: each test site's error when its own fold held it out
(unseen) against the three folds that trained on it (seen), on the same test cases.

    python experiments/exp02_other_folds/cross_fold.py
    python experiments/exp02_other_folds/cross_fold.py --dir ramhead=<dir> ... --out <dir>

Default fold results: results/exp02/<fold>. The Ram Head fold there is experiment 01's
checkpoints re-scored with the current evaluation code, so all four folds share one GP code
path. Writes cross_fold.md and cross_fold.json to --out (results/exp02).

Checks before any number (the script stops if one fails):
  * every fold scored the same test cases (case id, site, hour) with all three methods;
  * every fold used the same dataset build and the same eddy-third cuts;
  * the GP, which does not train, gave identical per-case errors in every fold.

Per site s and method m (VCNN-Residual, V-CNN), per test case c at s:
    unseen(c) = error of fold s's model;  seen(c) = mean error of the other three folds' models
    gap       = mean over cases of unseen - seen, with a 95% t interval over cases
    relative  = gap / mean seen
Metrics: vector RMSE (headline) and CRPS, m/s; for VCNN-Residual also calibrated 90% coverage
(unseen minus seen). Subsets: all cases and each site's most eddy-active third (the cut
eval_windows.py used). "All sites" pools the 800 cases, each against its own site's folds.
Consecutive test hours are 9 h apart, so neighbouring cases are correlated and the
intervals are optimistic.
"""

import argparse
import csv
import json
import os

import numpy as np
from scipy import stats

FOLDS = ("ramhead", "north_passage", "east_bays", "west_edge")
NAMES = {"ramhead": "Ram Head", "north_passage": "north passage",
         "east_bays": "east bays", "west_edge": "west edge"}
LABEL = {"vcnn_residual": "VCNN-Residual", "vcnn": "V-CNN", "gp": "GP"}
METRICS = {"vcnn_residual": ("rmse_vector", "crps", "cov90_cal"), "vcnn": ("rmse_vector", "crps")}
METRIC_NAMES = {"rmse_vector": "vector RMSE", "crps": "CRPS", "cov90_cal": "coverage 90% (cal)"}
FIELDS = ("rmse_vector", "crps", "cov90_cal", "eddy_share")


def load(d):
    """Per-case table {(method, case): {metric: value}}, the case keys, and summary.json."""
    rows = list(csv.DictReader(open(os.path.join(d, "per_case.csv"))))
    tab = {(r["method"], int(r["case"])): {k: float(r[k]) if r[k] else np.nan for k in FIELDS}
           for r in rows}
    keys = sorted((int(r["case"]), r["site"], int(r["hour"])) for r in rows if r["method"] == "vcnn")
    for m in LABEL:
        assert sorted(c for (mm, c) in tab if mm == m) == [k[0] for k in keys], (d, m)
    assert len(rows) == 3 * len(keys), d
    return {"tab": tab, "keys": keys, "summary": json.load(open(os.path.join(d, "summary.json")))}


def interval(d):
    """Mean, 95% t interval and two-sided p of a vector of paired differences."""
    n, m = len(d), float(np.mean(d))
    if n < 2 or np.std(d) == 0:
        return m, [float("nan")] * 2, float("nan")
    se = float(np.std(d, ddof=1) / np.sqrt(n))
    h = float(stats.t.ppf(0.975, n - 1)) * se
    return m, [m - h, m + h], float(2 * stats.t.sf(abs(m) / se, n - 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", action="append", default=[], help="fold=results_dir, overrides a default")
    p.add_argument("--out", default="results/exp02")
    a = p.parse_args()
    dirs = {f: f"results/exp02/{f}" for f in FOLDS}
    for item in a.dir:
        f, d = item.split("=", 1)
        assert f in FOLDS, f
        dirs[f] = d
    R = {f: load(dirs[f]) for f in FOLDS}

    # ---- checks ------------------------------------------------------------- #
    ref = R["ramhead"]
    for f in FOLDS:
        s = R[f]["summary"]
        assert s["fold"] == f, f"{dirs[f]} holds fold {s['fold']}, expected {f}"
        assert R[f]["keys"] == ref["keys"], f"{f}: test cases differ from the Ram Head fold's"
        assert s["dataset_id"] == ref["summary"]["dataset_id"], f"{f}: another dataset build"
        assert s["eddy_top_third_cut"] == ref["summary"]["eddy_top_third_cut"], f"{f}: eddy cuts"
    gp_dev = max(abs(R[f]["tab"][("gp", c)]["rmse_vector"] - ref["tab"][("gp", c)]["rmse_vector"])
                 for f in FOLDS for c, _, _ in ref["keys"])
    assert gp_dev <= 1e-9, f"GP per-case errors differ across folds by up to {gp_dev}"

    site_of = {c: s for c, s, _ in ref["keys"]}
    cut = ref["summary"]["eddy_top_third_cut"]
    cases = {}
    for subset in ("all", "eddy_top_third"):
        for s in FOLDS:
            cases[s, subset] = [c for c, cs, _ in ref["keys"] if cs == s and (
                subset == "all" or ref["tab"][("vcnn", c)]["eddy_share"] >= cut[s])]
        cases["all_sites", subset] = sorted(c for s in FOLDS for c in cases[s, subset])

    def err(fold, m, c, k):
        return R[fold]["tab"][(m, c)][k]

    out = {"dirs": dirs, "dataset_id": ref["summary"]["dataset_id"],
           "val_cases_id": {f: R[f]["summary"].get("val_cases_id") for f in FOLDS},
           "conformal": {f: R[f]["summary"]["conformal"] for f in FOLDS},
           "gp_max_abs_diff_across_folds": gp_dev, "matrix_rmse_vector": {}, "gaps": []}

    # ---- every fold's model at every site ------------------------------------ #
    for m in LABEL:
        out["matrix_rmse_vector"][m] = {
            s: {f: float(np.mean([err(f, m, c, "rmse_vector") for c in cases[s, "all"]])) for f in FOLDS}
            for s in FOLDS}

    # ---- unseen vs seen ------------------------------------------------------ #
    for subset in ("all", "eddy_top_third"):
        for s in FOLDS + ("all_sites",):
            cs = cases[s, subset]
            for m, keys in METRICS.items():
                for k in keys:
                    u = np.array([err(site_of[c], m, c, k) for c in cs])
                    sn = np.array([np.mean([err(f, m, c, k) for f in FOLDS if f != site_of[c]])
                                   for c in cs])
                    g, ci, pv = interval(u - sn)
                    rec = {"site": s, "subset": subset, "method": m, "metric": k, "n": len(cs),
                           "unseen": float(u.mean()), "seen": float(sn.mean()), "gap": g,
                           "ci95": ci, "p": pv}
                    if k != "cov90_cal":
                        rec["relative"] = g / float(sn.mean())
                        rec["share_unseen_worse"] = float(np.mean(u > sn))
                    out["gaps"].append(rec)

    # ---- write ---------------------------------------------------------------- #
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "cross_fold.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    name = lambda s: "all sites" if s == "all_sites" else NAMES[s]
    L = ["# Experiment 02: each site unseen vs seen", "",
         "Fold results: " + ", ".join(f"{NAMES[f]} `{dirs[f]}`" for f in FOLDS) + ".",
         f"Checks passed: the same {len(ref['keys'])} test cases and dataset build "
         f"`{out['dataset_id']}` in every fold; GP per-case errors identical across folds "
         f"(max difference {gp_dev:.1e} m/s).", "",
         "## Vector RMSE (m/s) of each fold's model at each site", "",
         "Rows: test site. Columns: the fold, named after the site it never saw. Bold = unseen.", ""]
    for m in LABEL:
        L += [f"**{LABEL[m]}**" + (" (does not train: identical in every fold)" if m == "gp" else ""), "",
              "| site | " + " | ".join(f"{NAMES[f]} fold" for f in FOLDS) + " |",
              "|---|" + "---|" * len(FOLDS)]
        for s in FOLDS:
            v = out["matrix_rmse_vector"][m][s]
            L.append(f"| {NAMES[s]} | " + " | ".join(
                (f"**{v[f]:.4f}**" if f == s else f"{v[f]:.4f}") for f in FOLDS) + " |")
        L.append("")
    fmt_ci = lambda ci, n=4: "-" if np.isnan(ci[0]) else f"{ci[0]:+.{n}f} to {ci[1]:+.{n}f}"
    for subset, title in (("all", "all cases"), ("eddy_top_third", "most eddy-active third")):
        L += [f"## Unseen minus seen, {title}", "",
              "Gap in m/s; relative = gap / seen; seen = mean of the three folds that trained there.", "",
              "| site | method | metric | n | unseen | seen | gap | 95% CI | relative | unseen worse in |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in out["gaps"]:
            if r["subset"] != subset or r["metric"] == "cov90_cal":
                continue
            L.append(f"| {name(r['site'])} | {LABEL[r['method']]} | {METRIC_NAMES[r['metric']]} | {r['n']} | "
                     f"{r['unseen']:.4f} | {r['seen']:.4f} | {r['gap']:+.4f} | {fmt_ci(r['ci95'])} | "
                     f"{100 * r['relative']:+.1f}% | {100 * r['share_unseen_worse']:.0f}% |")
        L += ["", f"Calibrated 90% coverage, VCNN-Residual, {title}:", "",
              "| site | n | unseen | seen | difference | 95% CI |", "|---|---|---|---|---|---|"]
        for r in out["gaps"]:
            if r["subset"] == subset and r["metric"] == "cov90_cal":
                L.append(f"| {name(r['site'])} | {r['n']} | {r['unseen']:.3f} | {r['seen']:.3f} | "
                         f"{r['gap']:+.3f} | {fmt_ci(r['ci95'], 3)} |")
        L.append("")
    L += ["Conformal factors (each fold's validation B): " + "; ".join(
              f"{NAMES[f]} fold VCNN-Residual {out['conformal'][f]['vcnn_residual']:.3f}, "
              f"GP {out['conformal'][f]['gp']:.3f}" for f in FOLDS) + ".", "",
          "Consecutive test hours are 9 h apart, so neighbouring cases are correlated; the "
          "intervals treat them as independent and are optimistic."]
    with open(os.path.join(a.out, "cross_fold.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
