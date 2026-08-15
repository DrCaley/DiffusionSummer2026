"""
Precompute per-frame ANALOG tables for analog-residual training (professor's idea).

For every training frame f, find the k most-similar OTHER frames by conditioning
similarity — matched on the temporal-prior fields (13h/25h), which are the dominant,
path-independent part of the conditioning. Same temporal guards as the evaluation's
empirical_neighbours (guard: exclude |f-g|<=48 trivially-correlated frames; min_sep
between picks) so analogs are genuinely independent weather, not adjacent hours.

The analog set for f is a sample from the EMPIRICAL conditional distribution
p(field | priors ~ priors_f) — the "dataset's uncertainty distribution" the residual
model should learn to represent.

Saves Models/analogs_train.npz: frames (Nv,), analogs (Nv, k) absolute frame indices.

  /venv/main/bin/python "Conditional DDPM/precompute_analogs.py" --k 32
"""
import argparse, os, sys, time
import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, ".."))
for _p in (_root, os.path.join(_root, "Utils"), os.path.join(_root, "utils")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from cond_dataset import ConditionalOceanDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    ap.add_argument("--data_std", type=float, default=0.10628)
    ap.add_argument("--split", type=int, default=0, help="0=train")
    ap.add_argument("--lags", type=lambda s: tuple(int(x) for x in s.split(",")), default=(13, 25))
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--guard", type=int, default=48)
    ap.add_argument("--min_sep", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--out", default="Models/analogs_train.npz")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = ConditionalOceanDataset(args.pickle, split=args.split, lags=args.lags,
                                 data_mean=0.0, data_std=args.data_std,
                                 path_steps=90, deterministic=True)
    ocean = ~ds.land_mask.cpu().numpy().astype(bool)
    valid = ds.valid.astype(np.int64)                      # absolute frame indices
    Nv = len(valid)
    print(f"device={device}  split={args.split}  Nv={Nv}  k={args.k}")

    # priors matrix: (Nv, 2*len(lags)*n_ocean) — the conditioning signature of each frame
    oc_t = torch.from_numpy(ocean)
    feats = []
    for f in valid:
        pr = torch.cat([ds.fields[int(f) - L] for L in args.lags], dim=0)  # (4,H,W)
        feats.append(pr[:, oc_t].reshape(-1))
    P = torch.stack(feats).to(device)                      # (Nv, D)
    print(f"priors matrix {tuple(P.shape)}  ({P.numel()*4/1e9:.2f} GB)")

    sq = (P ** 2).sum(dim=1)                               # (Nv,)
    frames_t = torch.from_numpy(valid).to(device)
    analogs = np.zeros((Nv, args.k), dtype=np.int64)
    dists = np.zeros((Nv, args.k), dtype=np.float32)     # matching distances (for kernel weighting)
    t0 = time.time()
    n_cand = args.k * 12                                   # headroom for guard/min_sep filtering
    for s in range(0, Nv, args.chunk):
        e = min(s + args.chunk, Nv)
        D = (sq[s:e, None] + sq[None, :] - 2.0 * (P[s:e] @ P.T)).clamp_(min=0)  # squared L2, (chunk, Nv)
        # mask temporal guard in absolute-frame space
        df = (frames_t[s:e, None] - frames_t[None, :]).abs()
        D.masked_fill_(df <= args.guard, float("inf"))
        idx_sorted_t = torch.argsort(D, dim=1)[:, :n_cand]
        d_cand = torch.gather(D, 1, idx_sorted_t).cpu().numpy()         # candidate distances
        idx_sorted = idx_sorted_t.cpu().numpy()                         # candidate cols
        for r in range(e - s):
            picks, pdists = [], []
            for ci, c in enumerate(idx_sorted[r]):
                g = int(valid[c])
                if any(abs(g - p) < args.min_sep for p in picks):
                    continue
                picks.append(g); pdists.append(float(d_cand[r, ci]))
                if len(picks) == args.k:
                    break
            if len(picks) < args.k:                        # extremely unlikely; pad by repeat
                pad = args.k - len(picks)
                picks += picks[:pad]; pdists += pdists[:pad]
            analogs[s + r] = picks
            dists[s + r] = pdists
        if (s // args.chunk) % 5 == 0:
            print(f"  {e}/{Nv}  ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, frames=valid, analogs=analogs, dists=dists,
             k=args.k, guard=args.guard, min_sep=args.min_sep, lags=np.array(args.lags))
    # sanity: report mean |analog gap| and self-exclusion
    gaps = np.abs(analogs - valid[:, None])
    print(f"wrote {args.out}  | min |f-analog| = {gaps.min()} (must be > {args.guard})  "
          f"median gap = {np.median(gaps):.0f} frames")


if __name__ == "__main__":
    main()
