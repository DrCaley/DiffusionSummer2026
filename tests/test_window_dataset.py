"""
Checks a built full-island dataset against the window rules for one fold, on real samples
(training draws, the fold's validation cases, and the shared test cases).

    python tests/test_window_dataset.py [--data Datasets/full_island] [--fold ramhead] [--n 500]
"""

import argparse
import os
import sys

import numpy as np
import torch

_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for _p in (os.path.join(_root, "common"), os.path.join(_root, "baselines"), os.path.join(_root, "data")):
    sys.path.insert(0, _p)

from window_dataset import FullIsland, TrainWindows, CaseWindows
from build_full_island_dataset import (TEST_SITES, BUFFER, OCEAN_MIN, OCEAN_MAX, TIP_INSIDE,
                                       PATH_STEPS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Datasets/full_island")
    p.add_argument("--fold", default="ramhead")
    p.add_argument("--n", type=int, default=500)
    a = p.parse_args()
    torch.manual_seed(0)
    isl = FullIsland(a.data)
    wx, wy, d = isl.wx, isl.wy, isl.data_std
    tips = np.load(os.path.join(a.data, "static.npz"))["tips"]
    sx, sy = TEST_SITES[a.fold]
    allowed = {tuple(c) for c in isl.corners(a.fold)}
    seen_hours, seen_corners = set(), set()

    def check(s, split):
        t, x0, y0 = s["hour"], s["x0"], s["y0"]
        assert s["target"].shape == (2, wx, wy) and s["obs4"].shape == (4, wx, wy)
        assert s["vin5"].shape == (5, wx, wy) and s["ocean"].shape == (1, wx, wy)
        assert isl.label[t] == {"train": 0, "val": 1, "test": 2}[split], (split, t)
        oc = isl.ocean[x0:x0 + wx, y0:y0 + wy]
        assert np.array_equal(s["ocean"][0] > 0.5, oc)
        raw = np.asarray(isl.fields[t, :, x0:x0 + wx, y0:y0 + wy])
        assert np.allclose(s["target"] * d, raw, atol=1e-6), "normalisation"
        assert not s["target"][:, ~oc].any(), "land not zero"
        path = s["obs4"][2] > 0.5
        assert path.any() and not (path & ~oc).any(), "path leaves the ocean"
        assert np.array_equal(s["obs4"][:2][:, path], s["target"][:, path]), "observed values"
        assert not s["obs4"][:2][:, ~path].any(), "values off the path"
        assert np.array_equal(s["obs4"][3] > 0.5, oc)
        assert np.array_equal(s["vin5"][3] > 0.5, path) and np.array_equal(s["vin5"][4] > 0.5, oc)
        assert path.sum() <= PATH_STEPS[1]
        if split != "test":
            frac = oc.mean()
            assert OCEAN_MIN - 1e-9 <= frac <= OCEAN_MAX + 1e-9, frac
            assert tips[x0 + TIP_INSIDE:x0 + wx - TIP_INSIDE, y0 + TIP_INSIDE:y0 + wy - TIP_INSIDE].any()
            assert (x0, y0) in allowed
            touch = (x0 < sx + wx + BUFFER and x0 + wx > sx - BUFFER
                     and y0 < sy + wy + BUFFER and y0 + wy > sy - BUFFER)
            assert not touch, f"window ({x0},{y0}) touches the held-out site"

    tw = TrainWindows(isl, a.fold, a.n)
    for i in range(a.n):
        s = tw[i]
        check(s, "train")
        seen_hours.add(s["hour"]); seen_corners.add((s["x0"], s["y0"]))
    n_cases = 0
    for split, label in (("val_a", "val"), ("val_b", "val"), ("test", "test")):
        cw = CaseWindows(isl, split, fold=a.fold)
        for i in range(len(cw)):
            s = cw[i]
            check(s, label)
        s1, s2 = cw[0], cw[0]
        assert np.array_equal(s1["obs4"], s2["obs4"]), f"{split} not deterministic"
        n_cases += len(cw)
    if a.fold == "ramhead":                       # experiment 01's lists, unchanged
        for split in ("val_a", "val_b"):
            assert isl.case_list(split, "ramhead") == isl.cases[split], split
    print(f"OK: fold {a.fold}: {a.n} training samples ({len(seen_hours)} hours, {len(seen_corners)} "
          f"corners) and {n_cases} fixed cases pass every rule; dataset {isl.dataset_id}, "
          f"val cases {isl.val_cases_id}, data_std {d:.6f}")


if __name__ == "__main__":
    main()
