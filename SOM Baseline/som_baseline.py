"""
Self-Organizing Map baseline for sparse ocean-current reconstruction
(McCammon, Jia & Zhang, "Predicting Time-Varying Flow Fields Using Sparse
Observations with Self-Organizing Maps," IEEE/OES AUV Symposium 2024).

A SOM is trained on full training flow fields; its nodes become a topologically
ordered codebook of prototypical flow patterns. At inference, the sparse robot-path
observations select the best-matching unit (BMU) over the OBSERVED cells only, and
that node's full field is returned — a deterministic, data-driven reconstruction.
Unlike our stream-function model the codebook is NOT divergence-free, so it can
represent the raw field's divergent component; it is trained and evaluated on RAW
fields, which is the fair setting for this baseline.

This file is standalone (numpy only). Train a codebook:
  python "SOM Baseline/som_baseline.py" train --raw_pickle Datasets/pickles/data_raw_chrono.pickle \
      --grid 12 --epochs 25 --n_train 4000 --out Models/som_codebook.npz
Self-test:
  python "SOM Baseline/som_baseline.py" selftest
"""
import argparse
import os
import sys

import numpy as np


class SOM:
    """Kohonen SOM with online training, Gaussian neighborhood, exponential decay."""

    def __init__(self, grid, dim, seed=0):
        self.gm, self.gn = grid
        self.n_nodes = self.gm * self.gn
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        gy, gx = np.mgrid[0:self.gm, 0:self.gn]
        self.coords = np.stack([gy.ravel(), gx.ravel()], axis=1).astype(np.float64)
        self.W = None

    def init_from_data(self, X):
        idx = self.rng.choice(len(X), self.n_nodes, replace=len(X) < self.n_nodes)
        self.W = X[idx].astype(np.float64).copy()

    def _bmu(self, x):
        return int(np.argmin(((self.W - x) ** 2).sum(axis=1)))

    def train(self, X, epochs, lr0=0.5, lr_end=0.01, sig0=None, sig_end=0.7,
              verbose=True):
        if self.W is None:
            self.init_from_data(X)
        if sig0 is None:
            sig0 = max(self.gm, self.gn) / 2.0
        N = len(X); total = max(epochs * N, 1); t = 0
        for ep in range(epochs):
            for i in self.rng.permutation(N):
                frac = t / total
                lr = lr0 * (lr_end / lr0) ** frac
                sig = sig0 * (sig_end / sig0) ** frac
                b = self._bmu(X[i])
                gd = ((self.coords - self.coords[b]) ** 2).sum(axis=1)
                h = np.exp(-gd / (2.0 * sig * sig))
                self.W += (lr * h)[:, None] * (X[i] - self.W)
                t += 1
            if verbose:
                print(f"  epoch {ep+1}/{epochs}  lr={lr:.3f} sig={sig:.2f} "
                      f"QE={self.quantization_error(X):.4f}", flush=True)

    def quantization_error(self, X):
        idx = self.rng.choice(len(X), min(500, len(X)), replace=False)
        d = np.sqrt(((X[idx][:, None, :] - self.W[None]) ** 2).sum(axis=2)).min(axis=1)
        return float(d.mean())


# --------------------------------------------------------------------------- #
def train_cli(args):
    _root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    for _p in (os.path.join(_root, "Utils"), os.path.join(_root, "utils"),
               os.path.join(_root, "DDPM", "model"), _root):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)
    from cond_dataset import ConditionalOceanDataset

    ds = ConditionalOceanDataset(args.raw_pickle, split=0, lags=(13, 25),
        data_mean=0.0, data_std=args.data_std, path_steps=90, deterministic=True)
    land_np = ds.land_mask.cpu().numpy().astype(bool)
    fields = ds.fields.cpu().numpy()                     # (N, 2, H, W) normalized
    H, W = land_np.shape
    N = fields.shape[0]
    rng = np.random.default_rng(args.seed)
    take = rng.choice(N, min(args.n_train, N), replace=False)
    X = fields[take].reshape(len(take), -1).astype(np.float64)   # (n, 2*H*W)
    print(f"training SOM {args.grid}x{args.grid} on {len(take)}/{N} raw fields, "
          f"dim={X.shape[1]}, epochs={args.epochs}")
    som = SOM((args.grid, args.grid), dim=X.shape[1], seed=args.seed)
    som.train(X, epochs=args.epochs)
    nodes = som.W.reshape(som.n_nodes, 2, H, W).astype(np.float32)
    nodes[:, :, land_np] = 0.0                           # keep land exactly zero
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, nodes=nodes, grid=np.array([args.grid, args.grid]),
             data_std=np.float32(args.data_std))
    print(f"saved {som.n_nodes} nodes -> {args.out}")


def selftest():
    """3 Gaussian clusters in 2-D. With RANDOM (not data) init the quantization
    error must drop sharply and nodes must spread to reach every cluster."""
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 0], [5, 9]], float)
    X = np.concatenate([c + rng.standard_normal((300, 2)) for c in centers])

    def full_qe(W):  # deterministic: every point to nearest node
        return float(np.sqrt(((X[:, None, :] - W[None]) ** 2).sum(2)).min(1).mean())

    som = SOM((4, 4), dim=2, seed=1)
    som.W = som.rng.standard_normal((som.n_nodes, 2)) * 8 + np.array([5, 3])  # random init
    qe0 = full_qe(som.W)
    som.train(X, epochs=25, verbose=False)
    qe1 = full_qe(som.W)
    owned = [int(np.argmin(((som.W - c) ** 2).sum(1))) for c in centers]
    print("--- SOM self-test (3 clusters, random init) ---")
    print(f"  QE {qe0:.3f} -> {qe1:.3f}  (should drop sharply)")
    print(f"  distinct nodes nearest to the 3 centers: {len(set(owned))}/3")
    ok = qe1 < 0.5 * qe0 and len(set(owned)) == 3
    print("  PASS" if ok else "  FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tp = sub.add_parser("train")
    tp.add_argument("--raw_pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    tp.add_argument("--data_std", type=float, default=0.10628)
    tp.add_argument("--grid", type=int, default=12)
    tp.add_argument("--epochs", type=int, default=25)
    tp.add_argument("--n_train", type=int, default=4000)
    tp.add_argument("--seed", type=int, default=0)
    tp.add_argument("--out", default="Models/som_codebook.npz")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "train":
        train_cli(a)
    else:
        selftest()
