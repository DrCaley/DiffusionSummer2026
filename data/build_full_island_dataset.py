"""
Build the full-island windowed dataset (experiment 01 onward).

Reads ``Datasets/full_datasets/full_dataset.mat`` (MATLAB v7.3) and writes, to
``--out_dir`` (default ``Datasets/full_island``):

  fields.npy    float32 (N, 2, 329, 242) memory-mapped .npy: u, v in m/s,
                axes (hour, component, east-west, north-south), land = 0
  static.npz    land, depth, lat, lon, tips  -- all (329, 242), same orientation
  hours.npz     ocean_time (N,) MATLAB datenum, label (N,) int8:
                0 train, 1 val, 2 test, -1 excluded
  windows.npz   allowed window corners per fold, (K, 2) int arrays of (x0, y0)
  cases.json    the fixed test cases (the same for every fold) and Ram Head's
                validation-A and validation-B cases, as experiment 01 used them
  fold_cases.json  validation-A and validation-B cases for every fold
  meta.json     every rule, count and statistic needed to reproduce or check it

A window with corner (x0, y0) is ``fields[t, :, x0:x0+94, y0:y0+44]``:
94 cells east-west by 44 north-south, the Ram Head shape.

Rules (see experiments/exp01_ramhead_fold/README.md):
  * land = mask == 0 or NaN in any frame; land velocity stored as 0
  * allowed window = ocean fraction in [0.60, 0.95] and a headland tip at least
    5 cells inside it
  * a fold drops every window overlapping its test site grown by 20 cells (1 km)
  * time: 336 h blocks aligned to the Ram Head calendar (block 0 starts
    2021-01-13 01:00), labelled train x5, val, test; 48 h guard; first 25 h out
  * data_std: std of pooled u, v over train hours and ocean cells outside all
    test sites grown by 20 cells (std-only normalisation, mean not subtracted)
  * validation cases, every fold: val hours x that fold's allowed corners,
    512 validation-A then 512 disjoint validation-B cases

Usage (repo root):
    python data/build_full_island_dataset.py --verify
    python data/build_full_island_dataset.py --fold_cases_only   # add fold_cases.json to a build
    python data/build_full_island_dataset.py --max_hours 2600 --out_dir /tmp/fi_smoke --verify
(a smoke build needs at least 2,600 hours to reach the first test block)
"""

import argparse
import datetime as dt
import hashlib
import json
import os

import h5py
import numpy as np
from scipy import ndimage as ndi

# --------------------------------------------------------------------------- #
# Fixed rules. Changing any of these changes the dataset; record it in NOTES.md.
# --------------------------------------------------------------------------- #
WIN_X, WIN_Y = 94, 44            # east-west, north-south (Ram Head shape)
OCEAN_MIN, OCEAN_MAX = 0.60, 0.95
TIP_MIN_LANDMASS = 200           # land cells; smaller pieces are islets
TIP_RADIUS = 12                  # cells (600 m) for the water-fraction disk
TIP_WATER_FRAC = 0.62
TIP_EDGE_FIRST = 3               # cells, excluded before the size filter
TIP_MIN_CELLS = 2                # 8-connected tip cells
TIP_EDGE_MARGIN = 10             # cells from the domain edge, excluded after
TIP_INSIDE = 5                   # tip must be this many cells inside a window
BUFFER = 20                      # cells (1 km) around a held-out test site
BLOCK, GUARD, MAX_LAG = 336, 48, 25
ROTATION = (0, 0, 0, 0, 0, 1, 2)  # train x5, val, test
ANCHOR = dt.datetime(2021, 1, 13, 1, 0)   # first hour of the Ram Head record
SEED = 20261130
N_VAL_A = N_VAL_B = 512
N_TEST_HOURS = 200
PATH_STEPS = (120, 200)
FOLD_CASES = "fold_cases.json"

# Test sites as (x0, y0) corners. Checked against the rules at build time.
TEST_SITES = {
    "ramhead": (173, 22),
    "north_passage": (113, 191),
    "east_bays": (188, 88),
    "west_edge": (0, 44),
}


def datenum(t: dt.datetime) -> float:
    """MATLAB datenum of a datetime."""
    frac = (t - dt.datetime(t.year, t.month, t.day)).total_seconds() / 86400.0
    return t.toordinal() + 366 + frac


def md5sum(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Time labels
# --------------------------------------------------------------------------- #
def time_labels(n_hours: int, anchor_idx: int) -> np.ndarray:
    h = np.arange(n_hours)
    block = (h - anchor_idx) // BLOCK                     # floor division
    lab = np.array(ROTATION, dtype=np.int8)[block % len(ROTATION)]
    change = np.flatnonzero(lab[:-1] != lab[1:])          # last hour before a change
    tainted = np.zeros(n_hours, dtype=bool)
    for c in change:
        tainted[max(0, c - GUARD + 1):min(n_hours, c + 1 + GUARD)] = True
    out = lab.copy()
    out[tainted] = -1
    out[:MAX_LAG] = -1
    return out


# --------------------------------------------------------------------------- #
# Window rules, computed in FILE orientation (rows = north, cols = east)
# --------------------------------------------------------------------------- #
def headland_tips(land_rc: np.ndarray) -> np.ndarray:
    ocean = ~land_rc
    coast = land_rc & ndi.binary_dilation(ocean, structure=np.ones((3, 3)))
    lab, n = ndi.label(land_rc)
    sizes = ndi.sum(land_rc, lab, range(1, n + 1))
    big = np.isin(lab, 1 + np.flatnonzero(sizes >= TIP_MIN_LANDMASS))
    yy, xx = np.mgrid[-TIP_RADIUS:TIP_RADIUS + 1, -TIP_RADIUS:TIP_RADIUS + 1]
    k = ((yy ** 2 + xx ** 2) <= TIP_RADIUS ** 2).astype(float)
    num = ndi.convolve(ocean.astype(float), k, mode="constant", cval=0.0)
    den = ndi.convolve(np.ones_like(ocean, float), k, mode="constant", cval=0.0)
    wf = num / den

    def edge(m):
        e = np.zeros_like(land_rc)
        e[:m] = e[-m:] = True
        e[:, :m] = e[:, -m:] = True
        return e

    tips = coast & big & (wf >= TIP_WATER_FRAC) & ~edge(TIP_EDGE_FIRST)
    lab2, n2 = ndi.label(tips, structure=np.ones((3, 3)))
    csz = ndi.sum(tips, lab2, range(1, n2 + 1))
    tips = np.isin(lab2, 1 + np.flatnonzero(csz >= TIP_MIN_CELLS))
    return tips & ~edge(TIP_EDGE_MARGIN)


def box_sum(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of a over every h x w box; result[r, c] is the box with top-left (r, c)."""
    ii = np.pad(a.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]


def window_rules(land_rc: np.ndarray, tips_rc: np.ndarray):
    """Ocean fraction and headland test for every window (file orientation)."""
    H, W = land_rc.shape
    nr, nc = H - WIN_Y + 1, W - WIN_X + 1
    frac = box_sum(~land_rc, WIN_Y, WIN_X) / (WIN_Y * WIN_X)
    inner = box_sum(tips_rc, WIN_Y - 2 * TIP_INSIDE, WIN_X - 2 * TIP_INSIDE)
    has_tip = inner[TIP_INSIDE:TIP_INSIDE + nr, TIP_INSIDE:TIP_INSIDE + nc] > 0
    assert frac.shape == has_tip.shape == (nr, nc)
    allowed = (frac >= OCEAN_MIN) & (frac <= OCEAN_MAX) & has_tip
    return frac, has_tip, allowed


def overlaps(nr: int, nc: int, site_xy, buf: int) -> np.ndarray:
    """(nr, nc) bool: window (r, c) overlaps the site window grown by buf."""
    x0, y0 = site_xy
    R, C = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
    return ((R < y0 + WIN_Y + buf) & (R + WIN_Y > y0 - buf)
            & (C < x0 + WIN_X + buf) & (C + WIN_X > x0 - buf))


# --------------------------------------------------------------------------- #
# Fixed cases
# --------------------------------------------------------------------------- #
def draw_val_cases(rng, val_hours, corners, n, seen):
    """n cases: uniform val hour x uniform corner, never repeating a (hour, corner) in seen."""
    out = []
    while len(out) < n:
        t = int(rng.choice(val_hours))
        x0, y0 = (int(z) for z in corners[rng.integers(len(corners))])
        if (t, x0, y0) in seen:
            continue
        seen.add((t, x0, y0))
        out.append({"id": len(out), "hour": t, "x0": x0, "y0": y0, "site": "training_region",
                    "n_steps": int(rng.integers(PATH_STEPS[0], PATH_STEPS[1] + 1)),
                    "path_seed": int(rng.integers(2 ** 31))})
    return out


def draw_main_cases(label, ramhead_corners):
    """cases.json: Ram Head's validation A and B, then the test cases, in the build's main
    random stream (seed SEED). Experiment 01 used exactly these lists."""
    rng = np.random.default_rng(SEED)
    seen = set()
    val_hours = np.flatnonzero(label == 1)
    val_a = draw_val_cases(rng, val_hours, ramhead_corners, N_VAL_A, seen)
    val_b = draw_val_cases(rng, val_hours, ramhead_corners, N_VAL_B, seen)
    th = np.flatnonzero(label == 2)
    pick = np.unique(np.linspace(0, len(th) - 1, min(N_TEST_HOURS, len(th))).round().astype(int))
    test = []
    for i in pick:
        n_steps = int(rng.integers(PATH_STEPS[0], PATH_STEPS[1] + 1))
        seed = int(rng.integers(2 ** 31))
        for name, (x0, y0) in TEST_SITES.items():
            test.append({"id": len(test), "hour": int(th[i]), "x0": x0, "y0": y0, "site": name,
                         "n_steps": n_steps, "path_seed": seed})
    return val_a, val_b, test, int(len(pick))


def fold_cases_from(label, win, cases):
    """fold_cases.json contents. Same rule for every fold. Ram Head keeps the lists in
    cases.json (experiment 01's); fold i of TEST_SITES draws from its own stream,
    default_rng([SEED, i]), so adding folds never changes Ram Head's cases or the tests."""
    val_hours = np.flatnonzero(label == 1)
    folds = {}
    for i, fold in enumerate(TEST_SITES):
        if fold == "ramhead":
            folds[fold] = {"val_a": cases["val_a"], "val_b": cases["val_b"]}
            continue
        rng, seen = np.random.default_rng([SEED, i]), set()
        corners = win[f"train_{fold}"]
        a = draw_val_cases(rng, val_hours, corners, N_VAL_A, seen)
        b = draw_val_cases(rng, val_hours, corners, N_VAL_B, seen)
        folds[fold] = {"val_a": a, "val_b": b}
    return {"rule": ("per fold: val hours x the fold's allowed corners, 512 validation-A then "
                     "512 disjoint validation-B; ramhead = cases.json lists (main stream), "
                     "fold i of TEST_SITES = default_rng([seed, i])"),
            "seed": SEED, "folds": folds}


def write_fold_cases(out_dir):
    """Write fold_cases.json from a build's hours, windows and cases (no source file needed)."""
    label = np.load(os.path.join(out_dir, "hours.npz"))["label"]
    with open(os.path.join(out_dir, "cases.json")) as fh:
        cases = json.load(fh)
    with np.load(os.path.join(out_dir, "windows.npz")) as win:
        fc = fold_cases_from(label, win, cases)
    with open(os.path.join(out_dir, FOLD_CASES), "w") as fh:
        json.dump(fc, fh)
    print(f"wrote {FOLD_CASES}: " + ", ".join(
        f"{k} {len(v['val_a'])}+{len(v['val_b'])}" for k, v in fc["folds"].items()))


def verify_cases(out_dir):
    """Check cases.json and fold_cases.json against the rules; needs only the small files."""
    lab = np.load(os.path.join(out_dir, "hours.npz"))["label"]
    win = np.load(os.path.join(out_dir, "windows.npz"))
    cases = json.load(open(os.path.join(out_dir, "cases.json")))
    fc = json.load(open(os.path.join(out_dir, FOLD_CASES)))
    # 1. both files are exactly what the rules and seeds give (so a rebuild reproduces them)
    va, vb, te, _ = draw_main_cases(lab, win["train_ramhead"])
    assert cases == {"val_a": va, "val_b": vb, "test": te}, "cases.json does not reproduce"
    assert fc == fold_cases_from(lab, win, cases), f"{FOLD_CASES} does not reproduce"
    # 2. test cases: test hours, at the site corners
    for c in cases["test"]:
        assert lab[c["hour"]] == 2 and (c["x0"], c["y0"]) == TEST_SITES[c["site"]], c
    # 3. every fold: val hours, its own corners, clear of its site + BUFFER, A and B disjoint
    assert list(fc["folds"]) == list(TEST_SITES)
    for fold, (sx, sy) in TEST_SITES.items():
        corners = {tuple(int(v) for v in c) for c in win[f"train_{fold}"]}
        a, b = fc["folds"][fold]["val_a"], fc["folds"][fold]["val_b"]
        assert len(a) == N_VAL_A and len(b) == N_VAL_B, fold
        for c in a + b:
            x0, y0 = c["x0"], c["y0"]
            assert lab[c["hour"]] == 1 and (x0, y0) in corners, (fold, c)
            assert not (x0 < sx + WIN_X + BUFFER and x0 + WIN_X > sx - BUFFER
                        and y0 < sy + WIN_Y + BUFFER and y0 + WIN_Y > sy - BUFFER), (fold, c)
            assert PATH_STEPS[0] <= c["n_steps"] <= PATH_STEPS[1], (fold, c)
        assert not ({(c["hour"], c["x0"], c["y0"]) for c in a}
                    & {(c["hour"], c["x0"], c["y0"]) for c in b}), fold
    print(f"verify_cases OK: cases.json and {FOLD_CASES} reproduce from the seeds; "
          f"{len(cases['test'])} test cases; every fold's validation cases follow the rules")


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mat", default="Datasets/full_datasets/full_dataset.mat")
    p.add_argument("--out_dir", default="Datasets/full_island")
    p.add_argument("--chunk", type=int, default=256, help="hours per read")
    p.add_argument("--max_hours", type=int, default=0, help="smoke builds only")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--fold_cases_only", action="store_true",
                   help="existing build: write and check fold_cases.json only")
    args = p.parse_args()
    if args.fold_cases_only:
        write_fold_cases(args.out_dir)
        verify_cases(args.out_dir)
        return
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"source {args.mat}")
    src_md5 = md5sum(args.mat)
    f = h5py.File(args.mat, "r")
    N_all, H, W = f["us"].shape                          # (hours, 242, 329)
    N = min(N_all, args.max_hours) if args.max_hours > 0 else N_all
    assert (H, W) == (242, 329), (H, W)
    ot = f["ocean_time"][:].ravel().astype(np.float64)[:N]
    step_h = np.diff(ot) * 24.0
    assert np.allclose(step_h, 1.0, atol=1e-6), "ocean_time is not exactly hourly"
    anchor_idx = int(np.argmin(np.abs(ot - datenum(ANCHOR)))) if N > 192 else 192
    if N > 192:
        assert abs(ot[anchor_idx] - datenum(ANCHOR)) * 1440 < 1.0, "anchor hour not found"
    assert anchor_idx == 192, f"anchor index {anchor_idx}, expected 192"
    label = time_labels(N, anchor_idx)

    # ---- pass 1: land = mask == 0 or NaN in any frame ---------------------- #
    mask_land = f["mask"][()] < 0.5
    nan_any = np.zeros((H, W), dtype=bool)
    for a in range(0, N, args.chunk):
        b = min(N, a + args.chunk)
        nan_any |= np.isnan(f["us"][a:b]).any(0) | np.isnan(f["vs"][a:b]).any(0)
        print(f"\r  NaN scan {b}/{N}", end="", flush=True)
    print()
    land_rc = mask_land | nan_any
    extra = int((nan_any & ~mask_land).sum())
    print(f"land: mask {int(mask_land.sum())}, +{extra} cells NaN inside the mask, "
          f"ocean {int((~land_rc).sum())}")

    # ---- windows ----------------------------------------------------------- #
    tips_rc = headland_tips(land_rc)
    frac, has_tip, allowed = window_rules(land_rc, tips_rc)
    nr, nc = frac.shape
    sites = {}
    for name, (x0, y0) in TEST_SITES.items():
        ok = bool(allowed[y0, x0])
        sites[name] = {"x0": x0, "y0": y0, "ocean_frac": round(float(frac[y0, x0]), 4),
                       "headland_inside": bool(has_tip[y0, x0]), "passes_rules": ok}
        assert ok, f"test site {name} fails the window rules"
    folds = {}
    for name, xy in TEST_SITES.items():
        keep = allowed & ~overlaps(nr, nc, xy, BUFFER)
        rr, cc = np.nonzero(keep)
        folds[name] = np.stack([cc, rr], axis=1).astype(np.int32)     # (x0, y0)
    print(f"allowed windows {int(allowed.sum())} of {frac.size}; per fold: "
          + ", ".join(f"{k} {len(v)}" for k, v in folds.items()))

    # cells that may feed data_std: ocean, outside every test site grown by BUFFER
    keep_cells = ~land_rc.copy()
    for (x0, y0) in TEST_SITES.values():
        keep_cells[max(0, y0 - BUFFER):y0 + WIN_Y + BUFFER,
                   max(0, x0 - BUFFER):x0 + WIN_X + BUFFER] = False

    # ---- pass 2: write fields (transposed) and accumulate data_std --------- #
    out_fields = os.path.join(args.out_dir, "fields.npy")
    mm = np.lib.format.open_memmap(out_fields, mode="w+", dtype=np.float32, shape=(N, 2, W, H))
    land_T = land_rc.T
    keep_T = keep_cells.T
    s1 = s2 = 0.0
    n_vals = 0
    for a in range(0, N, args.chunk):
        b = min(N, a + args.chunk)
        u = np.nan_to_num(f["us"][a:b].astype(np.float32))
        v = np.nan_to_num(f["vs"][a:b].astype(np.float32))
        u[:, land_rc] = 0.0
        v[:, land_rc] = 0.0
        blk = np.stack([u.transpose(0, 2, 1), v.transpose(0, 2, 1)], axis=1)  # (B, 2, W, H)
        mm[a:b] = blk
        tr = label[a:b] == 0
        if tr.any():
            vals = blk[tr][:, :, keep_T].astype(np.float64)
            s1 += vals.sum()
            s2 += (vals ** 2).sum()
            n_vals += vals.size
        print(f"\r  writing {b}/{N}", end="", flush=True)
    print()
    mm.flush()
    del mm
    mean_ = s1 / n_vals
    data_std = float(np.sqrt(s2 / n_vals - mean_ ** 2))
    print(f"data_std {data_std:.6f} m/s (pooled u, v mean {mean_:.5f}, {n_vals:,} values)")

    # ---- static maps, hours, windows --------------------------------------- #
    np.savez(os.path.join(args.out_dir, "static.npz"),
             land=land_T, depth=f["h"][()].T.astype(np.float32),
             lat=f["lat_rho"][()].T, lon=f["lon_rho"][()].T, tips=tips_rc.T)
    np.savez(os.path.join(args.out_dir, "hours.npz"), ocean_time=ot, label=label)
    rr, cc = np.nonzero(allowed)
    np.savez(os.path.join(args.out_dir, "windows.npz"),
             allowed=np.stack([cc, rr], axis=1).astype(np.int32),
             **{f"train_{k}": v for k, v in folds.items()})

    # ---- fixed cases ------------------------------------------------------- #
    hrs = {k: np.flatnonzero(label == i) for k, i in (("train", 0), ("val", 1), ("test", 2))}
    val_a, val_b, test, n_test_hours = draw_main_cases(label, folds["ramhead"])
    with open(os.path.join(args.out_dir, "cases.json"), "w") as fh:
        json.dump({"val_a": val_a, "val_b": val_b, "test": test}, fh)

    meta = {
        "version": "full_island_v1",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "source": {"path": args.mat, "md5": src_md5, "hours_in_file": int(N_all)},
        "n_hours": int(N), "smoke_build": bool(args.max_hours),
        "fields": {"file": "fields.npy", "shape": [int(N), 2, int(W), int(H)], "dtype": "float32",
                   "units": "m/s", "axes": ["hour", "component(u east, v north)",
                                             "east-west", "north-south"]},
        "land": {"mask_land": int(mask_land.sum()), "nan_inside_mask": extra,
                 "ocean_cells": int((~land_rc).sum())},
        "time": {"anchor": ANCHOR.isoformat(), "anchor_index": anchor_idx, "block_hours": BLOCK,
                 "guard_hours": GUARD, "max_lag": MAX_LAG, "rotation": list(ROTATION),
                 "counts": {k: int(len(v)) for k, v in hrs.items()},
                 "excluded": int((label == -1).sum())},
        "data_std": data_std, "data_std_n_values": int(n_vals), "pooled_mean": float(mean_),
        "window": {"x": WIN_X, "y": WIN_Y, "ocean_min": OCEAN_MIN, "ocean_max": OCEAN_MAX,
                   "tip": {"min_landmass": TIP_MIN_LANDMASS, "radius": TIP_RADIUS,
                           "water_frac": TIP_WATER_FRAC, "edge_first": TIP_EDGE_FIRST,
                           "min_cells": TIP_MIN_CELLS, "edge_margin": TIP_EDGE_MARGIN,
                           "inside": TIP_INSIDE},
                   "positions": int(frac.size), "allowed": int(allowed.sum()),
                   "tip_cells": int(tips_rc.sum())},
        "buffer": BUFFER, "test_sites": sites,
        "folds": {k: int(len(v)) for k, v in folds.items()},
        "cases": {"val_a": len(val_a), "val_b": len(val_b), "test": len(test),
                  "test_hours": n_test_hours, "path_steps": list(PATH_STEPS), "seed": SEED},
        "note": ("us/vs differ from the paper's 5 m Ram Head file by 0.15 m/s RMS at identical "
                 "points and hours; numbers built on this file are not comparable with paper 1."),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: meta[k] for k in ("n_hours", "land", "time", "data_std", "folds")}, indent=1))

    write_fold_cases(args.out_dir)

    if args.verify:
        verify(args.out_dir, f, land_rc)
    f.close()


def verify(out_dir, f, land_rc):
    """Re-read what was written and check it against the source and the rules."""
    fields = np.load(os.path.join(out_dir, "fields.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(out_dir, "meta.json")))
    st = np.load(os.path.join(out_dir, "static.npz"))
    win = np.load(os.path.join(out_dir, "windows.npz"))
    hrs = np.load(os.path.join(out_dir, "hours.npz"))
    cases = json.load(open(os.path.join(out_dir, "cases.json")))
    N = fields.shape[0]
    rng = np.random.default_rng(0)
    # 1. orientation and values: a window equals the transposed source slice
    for t in rng.integers(0, N, 5):
        x0, y0 = TEST_SITES["ramhead"]
        src_u = np.nan_to_num(f["us"][int(t)][y0:y0 + WIN_Y, x0:x0 + WIN_X])
        src_u[land_rc[y0:y0 + WIN_Y, x0:x0 + WIN_X]] = 0.0
        assert np.array_equal(fields[int(t), 0, x0:x0 + WIN_X, y0:y0 + WIN_Y], src_u.T.astype(np.float32))
    # 2. finite, land exactly zero
    for t in rng.integers(0, N, 20):
        fr = np.asarray(fields[int(t)])
        assert np.isfinite(fr).all() and not fr[:, st["land"]].any()
    # 3. rules hold for every stored corner
    frac, has_tip, allowed = window_rules(land_rc, headland_tips(land_rc))
    for key in win.files:
        xy = win[key]
        assert allowed[xy[:, 1], xy[:, 0]].all(), key
        if key.startswith("train_"):
            site = TEST_SITES[key[len("train_"):]]
            assert not overlaps(*frac.shape, site, BUFFER)[xy[:, 1], xy[:, 0]].any(), key
    # 4. cases.json and fold_cases.json: see verify_cases (called below)
    lab = hrs["label"]
    # 5. no train hour within the guard of a val/test hour
    tr = np.flatnonzero(lab == 0)
    other = np.flatnonzero(lab >= 1)
    if len(tr) and len(other):
        i = np.searchsorted(other, tr)
        left = other[np.clip(i - 1, 0, len(other) - 1)]
        right = other[np.clip(i, 0, len(other) - 1)]
        gap = int(np.minimum(np.abs(tr - left), np.abs(right - tr)).min())
        assert gap > GUARD, f"train hour within {gap} h of a val/test hour"
    verify_cases(out_dir)
    print(f"verify OK: orientation, land, rules for {len(win.files)} corner sets, "
          f"{sum(len(v) for v in cases.values())} cases, guard; data_std {meta['data_std']:.6f}")


if __name__ == "__main__":
    main()
