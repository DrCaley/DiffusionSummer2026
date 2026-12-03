"""
VCNN-Residual on full-island windows, one fold (experiments 01 and 02).

A frozen V-CNN (baselines/train_vcnn.py, same dataset build and fold) gives the mean
field; a diffusion UNet learns the residual R = truth - V-CNN mean. The diffusion
recipe is paper 1's CorrDiff, reused unchanged from train_corrdiff.py (VDiffusion,
ddim_sample_residual): v-prediction, cosine schedule T = 1000, Min-SNR gamma 5,
AdamW lr 2e-4 constant, batch 16, grad clip 1.0, EMA 0.999.

UNet input, 8 channels, in this order:
    noised residual (2) | observed u, observed v, observed mask, ocean mask (4) | V-CNN mean (2)
No past fields, no x/y position, no distance channels, no depth, no noise dial.

    python corrdiff/train_vcnn_residual.py --fold ramhead \
        --vcnn_ckpt Models/exp01/vcnn/vcnn_best.pt --save_dir Models/exp01/residual
"""

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, ".."))
for _p in (_root, os.path.join(_root, "common"), os.path.join(_root, "baselines"), _here):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual
from vcnn import VoronoiCNN
from window_dataset import FullIsland, TrainWindows, CaseWindows

N_OBS_CH = 4          # observed u, observed v, observed mask, ocean mask
IN_CH = 2 + N_OBS_CH + 2


def load_vcnn(path, isl, fold, device):
    """Frozen V-CNN; refuses a checkpoint from another dataset build, fold or scale."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key, want in (("dataset_id", isl.dataset_id), ("fold", fold), ("normalisation", "std_only")):
        if ck.get(key) != want:
            raise ValueError(f"V-CNN checkpoint {key}={ck.get(key)!r}, this run needs {want!r}")
    if abs(ck["data_std"] - isl.data_std) > 1e-12:
        raise ValueError("V-CNN data_std differs from the dataset's")
    # Absent in experiment-01 checkpoints, which predate fold_cases.json; their Ram Head
    # validation lists are the ones fold_cases.json repeats.
    if ck.get("val_cases_id", isl.val_cases_id) != isl.val_cases_id:
        raise ValueError(f"V-CNN checkpoint val_cases_id={ck['val_cases_id']!r}, "
                         f"this run needs {isl.val_cases_id!r}")
    net = VoronoiCNN(**ck["model_config"])
    net.load_state_dict(ck["model_state"])
    net.eval().to(device)
    for q in net.parameters():
        q.requires_grad_(False)
    return net, ck


@torch.no_grad()
def vcnn_mean(vcnn, vin5, ocean):
    return vcnn(vin5) * ocean


@torch.no_grad()
def diagnostic(ema, vcnn, diff, val, device, data_std, n_draws, steps, log):
    """Ensemble-mean vector RMSE (m/s) vs the V-CNN alone, and off-path / on-path spread."""
    from scipy.ndimage import distance_transform_edt
    r_ens, r_vc, ratio = [], [], []
    for i in range(len(val)):
        s = val[i]
        oc = torch.from_numpy(s["ocean"][0]).bool()
        vin = torch.from_numpy(s["vin5"])[None].to(device)
        ocd = torch.from_numpy(s["ocean"])[None].to(device)
        mean = vcnn_mean(vcnn, vin, ocd)                               # (1, 2, H, W)
        cond = torch.cat([torch.from_numpy(s["obs4"])[None].to(device), mean], dim=1)
        res = ddim_sample_residual(ema, cond, oc, diff, device, n_draws=n_draws,
                                   steps=steps, seed=int(s["case_id"]))
        draws = (mean + res).cpu().numpy()                             # (K, 2, H, W)
        tgt, m_np, o = s["target"], mean[0].cpu().numpy(), s["ocean"][0] > 0.5
        ens = draws.mean(0)
        r_ens.append(np.sqrt(((ens - tgt) ** 2).sum(0)[o].mean()) * data_std)
        r_vc.append(np.sqrt(((m_np - tgt) ** 2).sum(0)[o].mean()) * data_std)
        sd = np.sqrt(draws.var(0).sum(0))
        dist = distance_transform_edt(~(s["obs4"][2] > 0.5))
        near, far = o & (dist <= 5), o & (dist > 15)
        if near.any() and far.any():
            ratio.append((sd[far].mean() + 1e-8) / (sd[near].mean() + 1e-8))
    log(f"  >> DIAG ({len(val)} val_a cases, {n_draws} draws x {steps} steps): ensemble-mean "
        f"vector RMSE {np.mean(r_ens):.4f} m/s vs V-CNN {np.mean(r_vc):.4f} m/s, "
        f"spread off/on path {np.mean(ratio):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Datasets/full_island")
    p.add_argument("--fold", default="ramhead")
    p.add_argument("--vcnn_ckpt", default="Models/exp01/vcnn/vcnn_best.pt")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--samples_per_epoch", type=int, default=11639)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--min_snr", type=float, default=5.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--diag_every", type=int, default=10)
    p.add_argument("--diag_cases", type=int, default=16)
    p.add_argument("--keep_every", type=int, default=50, help="also keep a copy every N epochs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", default="Models/exp01/residual")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="2 epochs x 64 samples, 2 diag cases")
    args = p.parse_args()
    if args.smoke:
        args.epochs, args.samples_per_epoch, args.diag_every, args.diag_cases = 2, 64, 1, 2
    os.makedirs(args.save_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")

    isl = FullIsland(args.data)
    vcnn, vck = load_vcnn(args.vcnn_ckpt, isl, args.fold, device)
    train = TrainWindows(isl, args.fold, args.samples_per_epoch)
    val = CaseWindows(isl, "val_a", fold=args.fold, limit=args.diag_cases)
    tl = DataLoader(train, batch_size=args.batch, drop_last=True, num_workers=args.workers,
                    pin_memory=(device == "cuda"))

    model = UNet(in_ch=IN_CH, base_ch=args.base_ch, time_dim=args.time_dim, out_ch=2).to(device)
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    diff = VDiffusion(T=args.T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start = 0
    last_path = os.path.join(args.save_dir, "residual_last.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        assert ck["dataset_id"] == isl.dataset_id and ck["fold"] == args.fold
        assert ck.get("val_cases_id", isl.val_cases_id) == isl.val_cases_id
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); torch.set_rng_state(ck["torch_rng"])
        start = ck["epoch"] + 1

    logf = open(os.path.join(args.save_dir, "train_vcnn_residual.log"), "a")

    def log(m):
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()

    log(f"VCNN-Residual | dataset {isl.dataset_id} | val cases {isl.val_cases_id} | fold {args.fold} | device {device} | "
        f"UNet params {sum(q.numel() for q in model.parameters()):,} | in_ch {IN_CH} | "
        f"V-CNN {args.vcnn_ckpt} (epoch {vck['epoch']}, val {vck['val_rmse_vector_ms']:.4f} m/s) | "
        f"data_std {isl.data_std:.6f} | steps/epoch {len(train) // args.batch} | args {vars(args)}")

    for ep in range(start, args.epochs):
        model.train()
        t0, run, nb, skipped = time.time(), 0.0, 0, 0
        for b in tl:
            tgt = b["target"].to(device)
            obs4 = b["obs4"].to(device)
            oc = b["ocean"].to(device)                                  # (B, 1, H, W)
            mean = vcnn_mean(vcnn, b["vin5"].to(device), oc)
            x0 = (tgt - mean) * oc                                      # residual
            B = x0.shape[0]
            t = torch.randint(0, diff.T, (B,), device=device)
            eps = torch.randn_like(x0) * oc
            xt, a, s = diff.q_sample(x0, t, eps)
            v_tgt = diff.v_target(x0, eps, a, s)
            v_hat = model(torch.cat([xt * oc, obs4, mean], dim=1), t)
            w = diff.minsnr_w(t, args.min_snr)
            loss = (w * (v_hat - v_tgt) ** 2 * oc).sum() / oc.sum()
            if not torch.isfinite(loss):
                skipped += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(args.ema_decay).add_(pm, alpha=1 - args.ema_decay)
            run += float(loss)
            nb += 1
        log(f"epoch {ep:3d}  loss {run / max(nb, 1):.5f}  ({time.time() - t0:.0f}s, {nb} steps"
            f"{f', {skipped} non-finite skipped' if skipped else ''})")

        if (ep + 1) % args.diag_every == 0 or ep == args.epochs - 1:
            diagnostic(ema, vcnn, diff, val, device, isl.data_std,
                       n_draws=4 if args.smoke else 8, steps=16 if args.smoke else 50, log=log)
            state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                     "torch_rng": torch.get_rng_state(), "epoch": ep, "in_ch": IN_CH,
                     "channels": ["noised residual u", "noised residual v", "observed u",
                                  "observed v", "observed mask", "ocean mask", "V-CNN u", "V-CNN v"],
                     "dataset_id": isl.dataset_id, "val_cases_id": isl.val_cases_id,
                     "fold": args.fold, "data_std": isl.data_std,
                     "vcnn_ckpt": args.vcnn_ckpt, "vcnn_epoch": vck["epoch"], "args": vars(args)}
            torch.save(state, last_path)
            if (ep + 1) % args.keep_every == 0:
                torch.save(state, os.path.join(args.save_dir, f"residual_ep{ep + 1:03d}.pt"))
            log(f"  >> saved epoch {ep}")
    log("done.")
    logf.close()


if __name__ == "__main__":
    main()
