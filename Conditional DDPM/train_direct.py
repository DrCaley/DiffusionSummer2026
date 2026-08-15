"""
Direct-field conditional diffusion — faithful replication of the ANCHOR-FREE paradigm
(the comparison model). It samples the FULL (u,v) field directly, conditioned on
[observations | 13h/25h priors | geometry], with NO deterministic mean anchor.

This is deliberately identical to CorrDiff EXCEPT for the one paradigm difference:
  * CorrDiff:  x0 = truth - VCNN(obs);  cond = [obs|priors|geom | VCNN field]   (anchored residual)
  * direct  :  x0 = truth;              cond = [obs|priors|geom]                 (anchor-free field)
Same UNet, same VDiffusion core (cosine schedule, v-prediction, Min-SNR-gamma), same
standard Gaussian noise, same optimizer/EMA. So a head-to-head isolates the PARADIGM
(anchor-free full-field vs VCNN-anchored residual), nothing else.

Purpose: settle whether the anchor-free approach (higher directional spread, lower
accuracy) or CorrDiff (higher accuracy, tied r_overall) is the better approach here.

Diagnostic each checkpoint: sample fields for val frames, report ensemble-mean RMSE (m/s)
and off-path/on-path spread ratio (>1 = uncertainty correctly grows away from the path).

  /venv/main/bin/python "Conditional DDPM/train_direct.py" --epochs 300 --smoke
"""
import argparse, os, sys, time, copy
import numpy as np
import torch
from torch.utils.data import DataLoader

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, ".."))
for _p in (_root, os.path.join(_root, "Utils"), os.path.join(_root, "utils"),
           os.path.join(_root, "DDPM", "model"),
           os.path.join(_root, "Conditional DDPM", "testing"), _here):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from cond_dataset import ConditionalOceanDataset, cond_channels
from model import UNet
from train_corrdiff import VDiffusion, ddim_sample_residual   # reuse the VALIDATED core

EPS = 1e-8


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    p.add_argument("--data_std", type=float, default=0.10628)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--min_snr", type=float, default=5.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--lags", type=lambda s: tuple(int(x) for x in s.split(",")), default=(13, 25))
    p.add_argument("--path_steps", type=lambda s: tuple(int(x) for x in s.split(","))
                   if "," in s else int(s), default=(120, 200))
    p.add_argument("--diag_every", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save_dir", default="Models/direct")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None)
              and torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"device={device}  DIRECT-field conditional diffusion (anchor-free)  smoke={args.smoke}")

    train_ds = ConditionalOceanDataset(args.pickle, split=0, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=args.path_steps, deterministic=False)
    val_ds = ConditionalOceanDataset(args.pickle, split=1, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=90, deterministic=True)
    land = train_ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land
    ocean_t = torch.from_numpy(ocean_np); ocean_dev = ocean_t.to(device).float()[None, None]
    cond_ch = cond_channels(args.lags, has_bathy=getattr(train_ds, "has_bathy", False))
    print(f"cond_ch={cond_ch}  in_ch={2 + cond_ch}  train={len(train_ds)}")

    model = UNet(in_ch=2 + cond_ch, base_ch=args.base_ch, time_dim=args.time_dim, out_ch=2).to(device)
    print(f"params={sum(p.numel() for p in model.parameters()):,}")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    diff = VDiffusion(T=args.T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True, pin_memory=(device == "cuda"))

    logf = open(os.path.join(args.save_dir, "direct.log"), "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()

    epochs = 2 if args.smoke else args.epochs
    max_batches = 30 if args.smoke else 10 ** 9
    diag_every = 1 if args.smoke else args.diag_every

    for ep in range(epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            x0 = (batch["target"].to(device)) * ocean_dev          # DIRECT: x0 = truth field
            cond = batch["cond"].to(device)                        # [obs | priors | geom], NO mean
            B = x0.shape[0]
            t = torch.randint(0, diff.T, (B,), device=device)
            eps = torch.randn_like(x0) * ocean_dev                 # standard Gaussian noise
            xt, a, s = diff.q_sample(x0, t, eps)
            v_tgt = diff.v_target(x0, eps, a, s)
            v_hat = model(torch.cat([xt * ocean_dev, cond], dim=1), t)
            w = diff.minsnr_w(t, args.min_snr)
            loss = (w * (v_hat - v_tgt) ** 2 * ocean_dev).sum() / (ocean_dev.sum() * B)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm_ in zip(ema.parameters(), model.parameters()):
                    pe.mul_(args.ema_decay).add_(pm_, alpha=1 - args.ema_decay)
            run += loss.item(); nb += 1
        log(f"epoch {ep:3d}  loss {run/max(nb,1):.5f}  ({time.time()-t0:.0f}s, {nb} batches)")

        if (ep + 1) % diag_every == 0 or ep == epochs - 1:
            direct_diag(ema, val_ds, diff, ocean_np, ocean_t, device, args, log)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "epoch": ep,
                        "cond_ch": cond_ch, "kind": "direct", "data_std": args.data_std,
                        "lags": args.lags, "args": vars(args)},
                       os.path.join(args.save_dir, "direct_last.pt"))
    log("done."); logf.close()


@torch.no_grad()
def direct_diag(ema, val_ds, diff, ocean_np, ocean_t, device, args, log):
    from scipy.ndimage import distance_transform_edt
    idxs = np.linspace(0, len(val_ds) - 1, 4 if args.smoke else 6).astype(int)
    rmse_ms, spread_ratio = [], []
    for j in idxs:
        b = val_ds[int(j)]
        target = b["target"].numpy(); pm = b["cond"].numpy()[2] > 0.5
        res = ddim_sample_residual(ema, b["cond"].unsqueeze(0), ocean_t, diff, device,
                                   n_draws=(4 if args.smoke else 8),
                                   steps=(16 if args.smoke else 50), seed=int(j)).cpu().numpy()
        draws = [r * ocean_np[None] for r in res]                 # DIRECT: sampled fields (no mean added)
        mean = np.mean(draws, axis=0)
        rmse_ms.append(np.sqrt(((mean - target)[:, ocean_np] ** 2).mean()) * args.data_std)
        std = np.sqrt(np.stack(draws, 0).var(0).sum(0))           # (H,W) vector spread
        dist = distance_transform_edt(~pm)
        near = ocean_np & (dist <= 5); far = ocean_np & (dist > 15)
        spread_ratio.append((std[far].mean() + EPS) / (std[near].mean() + EPS))
    r = float(np.mean(rmse_ms)); sr = float(np.mean(spread_ratio))
    verdict = ("GOOD (off-path uncertainty grows)" if sr > 1.15 else
               "spread not growing off-path" if sr <= 1.05 else "ok")
    log(f"  >> DIAG  ens-mean RMSE {r:.4f} m/s  spread(off/on)={sr:.2f}  [{verdict}]")


if __name__ == "__main__":
    main()
