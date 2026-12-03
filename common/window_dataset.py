"""
Windowed samples from the full-island dataset (built by data/build_full_island_dataset.py).

Every sample is one 94 x 44 window at one hour, with a simulated robot path:

    target  (2, 94, 44)  true u, v divided by data_std; land = 0
    obs4    (4, 94, 44)  observed u, observed v (0 off the path), observed mask, ocean mask
    vin5    (5, 94, 44)  V-CNN input: Voronoi u, Voronoi v, distance to the nearest
                         observation / its window maximum, observed mask, ocean mask
    ocean   (1, 94, 44)  1 = water

One function, make_sample(), builds training, validation and test samples, so the
three can never differ in how inputs are formed. Callers put common/ and
baselines/ on sys.path (paths.py and vcnn.py are imported from there).
"""

import hashlib
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from paths import biased_walk_path
from vcnn import build_voronoi_input

STRAIGHT_BIAS = 0.75
SPLITS = {"train": 0, "val": 1, "test": 2}


class FullIsland:
    """Read-only view of a built full-island dataset directory."""

    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "meta.json")) as fh:
            self.meta = json.load(fh)
        # Identifies the exact build; stored in every checkpoint and checked on load.
        self.dataset_id = hashlib.sha1(
            json.dumps(self.meta, sort_keys=True).encode()).hexdigest()[:12]
        st = np.load(os.path.join(root, "static.npz"))
        self.land = st["land"].astype(bool)              # (329, 242)
        self.ocean = ~self.land
        self.label = np.load(os.path.join(root, "hours.npz"))["label"]
        with np.load(os.path.join(root, "windows.npz")) as w:
            self._win = {k: w[k] for k in w.files}
        with open(os.path.join(root, "cases.json")) as fh:
            self.cases = json.load(fh)
        # Validation cases per fold (fold_cases.json, added for experiment 02). Its id is
        # stored in checkpoints next to dataset_id; experiment 01's predate it.
        fc = os.path.join(root, "fold_cases.json")
        self.fold_cases, self.val_cases_id = None, None
        if os.path.exists(fc):
            with open(fc, "rb") as fh:
                raw = fh.read()
            self.fold_cases = json.loads(raw)["folds"]
            self.val_cases_id = hashlib.sha1(raw).hexdigest()[:12]
        self.data_std = float(self.meta["data_std"])
        self.wx = int(self.meta["window"]["x"])
        self.wy = int(self.meta["window"]["y"])
        self._fields = None                               # opened lazily, per process

    @property
    def fields(self) -> np.ndarray:
        if self._fields is None:
            self._fields = np.load(os.path.join(self.root, self.meta["fields"]["file"]),
                                   mmap_mode="r")
        return self._fields

    def __getstate__(self):                               # never pickle the memmap
        d = self.__dict__.copy()
        d["_fields"] = None
        return d

    def hours(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.label == SPLITS[split])

    def corners(self, fold: str) -> np.ndarray:
        return self._win[f"train_{fold}"]

    def case_list(self, split: str, fold: str | None = None) -> list:
        """Fixed cases: 'test' (the same for every fold) or a fold's 'val_a' / 'val_b'."""
        if split == "test":
            return self.cases["test"]
        if fold is None:
            raise ValueError(f"{split} cases belong to a fold: pass fold=")
        if self.fold_cases is None:
            raise FileNotFoundError(f"{self.root}/fold_cases.json is missing: run "
                                    "data/build_full_island_dataset.py --fold_cases_only")
        return self.fold_cases[fold][split]

    def window(self, t: int, x0: int, y0: int):
        """(2, wx, wy) normalised field and (wx, wy) ocean mask of one window."""
        f = np.asarray(self.fields[t, :, x0:x0 + self.wx, y0:y0 + self.wy],
                       dtype=np.float32) / self.data_std
        oc = self.ocean[x0:x0 + self.wx, y0:y0 + self.wy]
        assert f.shape == (2, self.wx, self.wy), f.shape
        return f, oc


def make_sample(isl: FullIsland, t: int, x0: int, y0: int, n_steps: int, path_seed: int) -> dict:
    target, ocean = isl.window(t, x0, y0)
    path = biased_walk_path(~ocean, n_steps=int(n_steps), seed=int(path_seed),
                            straight_bias=STRAIGHT_BIAS)
    path &= ocean
    obs = np.zeros_like(target)
    obs[:, path] = target[:, path]
    pm = path.astype(np.float32)
    om = ocean.astype(np.float32)
    obs4 = np.concatenate([obs, pm[None], om[None]], axis=0).astype(np.float32)
    vin5 = build_voronoi_input(obs, pm, om)
    return {"target": target, "obs4": obs4, "vin5": vin5, "ocean": om[None],
            "hour": int(t), "x0": int(x0), "y0": int(y0)}


class TrainWindows(Dataset):
    """Uniform random training hour x uniform random allowed corner, drawn fresh each time.

    ``len()`` is the number of samples per epoch; the index is ignored. Each DataLoader
    worker draws from its own generator seeded by torch, so a run is reproducible from
    ``torch.manual_seed`` alone.
    """

    def __init__(self, isl: FullIsland, fold: str, samples_per_epoch: int,
                 path_steps=(120, 200)):
        self.isl = isl
        self.h = isl.hours("train")
        self.c = isl.corners(fold)
        self.n = int(samples_per_epoch)
        self.lo, self.hi = (int(v) for v in path_steps)
        self._gen = None
        self._gen_seed = None
        assert len(self.h) and len(self.c), "no training hours or corners"

    def __len__(self) -> int:
        return self.n

    def _rng(self) -> np.random.Generator:
        info = torch.utils.data.get_worker_info()
        seed = info.seed if info is not None else torch.initial_seed()
        if self._gen is None or seed != self._gen_seed:
            self._gen = np.random.default_rng(seed % (2 ** 63))
            self._gen_seed = seed
        return self._gen

    def __getitem__(self, idx: int) -> dict:
        g = self._rng()
        t = int(self.h[g.integers(len(self.h))])
        x0, y0 = (int(v) for v in self.c[g.integers(len(self.c))])
        return make_sample(self.isl, t, x0, y0,
                           int(g.integers(self.lo, self.hi + 1)), int(g.integers(2 ** 31)))


class CaseWindows(Dataset):
    """A fixed case list: 'test' (the same for every fold) or a fold's 'val_a' / 'val_b'."""

    def __init__(self, isl: FullIsland, split: str, *, fold: str | None = None,
                 limit: int | None = None):
        self.isl = isl
        cases = isl.case_list(split, fold)
        self.cases = cases[:limit] if limit else cases

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, i: int) -> dict:
        c = self.cases[i]
        s = make_sample(self.isl, c["hour"], c["x0"], c["y0"], c["n_steps"], c["path_seed"])
        s["case_id"] = int(c["id"])
        s["site"] = c["site"]
        return s
