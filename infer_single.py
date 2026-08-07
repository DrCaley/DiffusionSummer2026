"""
Run RePaint inference once on a single test sample and save the result to a .pt file.

Usage:
    py infer_single.py
    py infer_single.py --sample 5 --segment_len 20 --out result.pt
"""

import argparse

import numpy as np
import torch

from dataset  import OceanCurrentDataset
from ddpm     import DDPM, UNet
from repaint  import repaint


# ---------------------------------------------------------------------------
# Robot path generator
# ---------------------------------------------------------------------------

def basic_robot_path(
    land_mask:    np.ndarray,
    segment_len:  int = 10,
    seed:         int | None = None,
) -> np.ndarray:
    """
    Two-segment straight-line path with a single random turn in the middle.

    The robot travels straight for `segment_len` steps, makes one random
    heading change (90 deg right, 45 deg right, straight, 45 deg left, or
    90 deg left), then travels straight for another `segment_len` steps.
    Total path length is at most 2 * segment_len + 1 cells.

    Uses 8-directional movement so 45 deg turns are exact on the grid.
    Steps that would enter land or leave the grid are skipped silently.

    Args:
        land_mask:   (H, W) bool, True = land
        segment_len: steps per straight segment (default 10)
        seed:        optional RNG seed

    Returns:
        path_mask: (H, W) bool, True = cells the robot visited
    """
    rng = np.random.default_rng(seed)
    H, W = land_mask.shape

    # 8 directions clockwise: N, NE, E, SE, S, SW, W, NW
    ALL_DIRS = [
        (-1,  0), (-1,  1), ( 0,  1), ( 1,  1),
        ( 1,  0), ( 1, -1), ( 0, -1), (-1, -1),
    ]

    ocean_cells = list(zip(*np.where(~land_mask)))
    if not ocean_cells:
        raise ValueError("No ocean cells found in land_mask.")

    start = ocean_cells[rng.integers(len(ocean_cells))]
    r, c  = int(start[0]), int(start[1])

    path_mask = np.zeros((H, W), dtype=bool)
    path_mask[r, c] = True

    target = 2 * segment_len + 1  # start cell + two full segments

    for _ in range(10_000):
        r, c    = int(start[0]), int(start[1])
        pm      = np.zeros((H, W), dtype=bool)
        pm[r, c] = True
        dir_idx = int(rng.integers(8))

        def walk(n, direction):
            nonlocal r, c
            for _ in range(n):
                dr, dc = ALL_DIRS[direction]
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and not land_mask[nr, nc]:
                    r, c = nr, nc
                    pm[r, c] = True
                else:
                    return False  # blocked
            return True

        seg1_ok = walk(segment_len, dir_idx)

        offset  = int(rng.choice([-2, -1, 0, 1, 2]))
        dir_idx = (dir_idx + offset) % 8

        seg2_ok = walk(segment_len, dir_idx)

        if seg1_ok and seg2_ok and pm.sum() == target:
            return pm

        # Try a fresh start position and heading next attempt
        start = ocean_cells[rng.integers(len(ocean_cells))]

    # Fallback: return whatever the last attempt produced
    return pm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle",      default="data.pickle")
    p.add_argument("--checkpoint",  default="checkpoints/best_model.pt")
    p.add_argument("--sample",      type=int, default=0,  help="test set index")
    p.add_argument("--segment_len", type=int, default=10, help="robot straight-segment length")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--T",           type=int, default=1000)
    p.add_argument("--base_ch",     type=int, default=64)
    p.add_argument("--time_dim",    type=int, default=256)
    p.add_argument("--out",         default="inference_result.pt")
    return p.parse_args()


def run_inference(model, diffusion, x0_true, land_mask, segment_len, seed, device):
    """Run RePaint once and return a result dict (all arrays are (H, W) numpy / float)."""
    path_mask = basic_robot_path(land_mask, segment_len=segment_len, seed=seed)

    x0_observed = x0_true.clone()
    path_t = torch.from_numpy(path_mask)
    x0_observed[:, ~path_t] = 0.0

    x0_pred = repaint(
        model, diffusion, x0_observed,
        path_mask, land_mask,
        device=device,
    )

    u_true = x0_true[0].numpy()
    v_true = x0_true[1].numpy()
    u_pred = x0_pred[0].numpy()
    v_pred = x0_pred[1].numpy()

    err = ((u_pred - u_true) ** 2 + (v_pred - v_true) ** 2) ** 0.5
    err[land_mask] = float("nan")

    return {
        "u_true": u_true, "v_true": v_true,
        "u_pred": u_pred, "v_pred": v_pred,
        "land_mask": land_mask, "path_mask": path_mask, "err": err,
        "path_cells": int(path_mask.sum()),
        "sample_idx": None, "seed": seed,
        "segment_len": segment_len,
    }


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ---- Load data ----
    test_ds   = OceanCurrentDataset(args.pickle, split=2)
    land_mask = test_ds.land_mask.numpy()
    x0_true   = test_ds[args.sample]

    # ---- Load model ----
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch  = ckpt_args.get("base_ch",  args.base_ch)
    time_dim = ckpt_args.get("time_dim", args.time_dim)
    T        = ckpt_args.get("T",        args.T)

    model = UNet(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    noise_std = ckpt.get("noise_std", None)
    if noise_std is None:
        train_ds  = OceanCurrentDataset(args.pickle, split=0)
        noise_std = float(train_ds.data[:, :, ~train_ds.land_mask].std())
        print(f"noise_std: {noise_std:.5f}  (computed from training data)")
    else:
        print(f"noise_std: {noise_std:.5f}  (from checkpoint)")

    diffusion = DDPM(T=T, device=device, noise_std=noise_std)

    # ---- Run RePaint ----
    print(f"Running RePaint (T={T}) …")
    result = run_inference(
        model, diffusion, x0_true, land_mask,
        args.segment_len, args.seed, device,
    )
    result["sample_idx"] = args.sample

    print(f"Path covers {result['path_cells']} / {(~land_mask).sum()} ocean cells")

    torch.save(result, args.out)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
