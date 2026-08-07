"""
Convert stjohn_hourly_5m_velocity_ramhead_v2.mat to data.pickle
in the format expected by OceanCurrentDataset.

Pickle format:  list of 3 arrays  [train, val, test]
Each array:     (H, W, 2, N)  float32  -- NaN at land cells

Chronological split (by time index):
  train : first 70%
  val   : next  15%
  test  : last  15%

Usage:
    python build_stjohn_pickle.py \
        --mat  stjohn_hourly_5m_velocity_ramhead_v2.mat \
        --out  data.pickle

"""
import argparse
import os
import pickle
import numpy as np
from scipy.io import loadmat


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mat", default="stjohn_hourly_5m_velocity_ramhead_v2.mat",
                   help="Path to the .mat file")
    p.add_argument("--out", default="data.pickle",
                   help="Output pickle path")
    p.add_argument("--train_frac", type=float, default=0.70)
    p.add_argument("--val_frac",   type=float, default=0.15)
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Loading {args.mat} ...")
    m = loadmat(args.mat)
    u = m["u"].astype(np.float32)   # (H, W, T)
    v = m["v"].astype(np.float32)   # (H, W, T)
    H, W, T = u.shape
    print(f"  u/v shape: ({H}, {W}, {T})")

    # --- Land mask: True where NaN in any component at any time ----
    # Use first timestep (land is constant)
    land_mask = np.isnan(u[:, :, 0]) | np.isnan(v[:, :, 0])
    n_ocean = (~land_mask).sum()
    n_land  = land_mask.sum()
    print(f"  land cells: {n_land}, ocean cells: {n_ocean}")

    # --- Chronological split ----------------------------------------
    n_train = int(T * args.train_frac)
    n_val   = int(T * args.val_frac)
    n_test  = T - n_train - n_val

    i_train = (0,            n_train)
    i_val   = (n_train,      n_train + n_val)
    i_test  = (n_train + n_val, T)

    print(f"  Split: train={n_train}, val={n_val}, test={n_test}")
    print(f"         train [{i_train[0]}:{i_train[1]}]  "
          f"val [{i_val[0]}:{i_val[1]}]  "
          f"test [{i_test[0]}:{i_test[1]}]")

    # --- Build (H, W, 2, N) arrays ----------------------------------
    # Stack u, v on axis 2 -> (H, W, 2, T)
    fields = np.stack([u, v], axis=2)   # (H, W, 2, T)

    def _split(a, b):
        return fields[:, :, :, a:b].copy()

    train_arr = _split(*i_train)
    val_arr   = _split(*i_val)
    test_arr  = _split(*i_test)

    # Verify shapes
    assert train_arr.shape == (H, W, 2, n_train)
    assert val_arr.shape   == (H, W, 2, n_val)
    assert test_arr.shape  == (H, W, 2, n_test)

    # --- Save -------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    # Attempt to read time array from MAT if present
    times = None
    if "ocean_time" in m:
        times = m["ocean_time"].flatten()
        # Build per-split time arrays
        times_train = times[i_train[0]:i_train[1]].copy()
        times_val   = times[i_val[0]:i_val[1]].copy()
        times_test  = times[i_test[0]:i_test[1]].copy()

    payload = {
        "train": train_arr,
        "val":   val_arr,
        "test":  test_arr,
        "start_indices": {"train": i_train[0], "val": i_val[0], "test": i_test[0]},
    }
    if times is not None:
        payload["times"] = {"train": times_train, "val": times_val, "test": times_test}

    with open(args.out, "wb") as f:
        pickle.dump(payload, f, protocol=4)

    size_mb = os.path.getsize(args.out) / 1e6
    print(f"\nSaved {args.out}  ({size_mb:.1f} MB)")
    print("  train:", train_arr.shape)
    print("  val:  ", val_arr.shape)
    print("  test: ", test_arr.shape)


if __name__ == "__main__":
    main()
