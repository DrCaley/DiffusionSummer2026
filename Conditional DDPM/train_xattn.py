"""
Cross-attention-conditioned diffusion (anchor-free), after Zhuang/Cheng/Duraisamy 2024.

Identical to train_direct.py EXCEPT the conditioning mechanism: `direct` channel-concatenates
[obs|priors|geom] onto the noisy field; here the conditioning is encoded to tokens and injected
via cross-attention (XAttnUNet). Same VDiffusion core (cosine, v-prediction, Min-SNR), same
Gaussian noise, same x0 = truth. So a head-to-head vs `direct` isolates cross-attention vs
channel-concat — the one conditioning lever we had not tested.

  /venv/main/bin/python "Conditional DDPM/train_xattn.py" --epochs 250 --smoke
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
from xattn_model import XAttnUNet
from train_corrdiff import VDiffusion

EPS = 1e-8


@torch.no_grad()
def ddim_sample_xattn(model, cond, ocean_t, diff, device, n_draws=8, steps=50, seed=0):
    """Sample n_draws full fields for ONE conditioning stack (cond passed SEPARATELY, not
    concatenated). Mirrors train_corrdiff.ddim_sample_residual but calls model(x, t, cond)."""
    B = n_draws
    H, W = ocean_t.shape[-2:]
    condB = cond.expand(B, -1, -1, -1).to(device)
    oc = ocean_t.to(device).float()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(B, 2, H, W, generator=g, device=device) * oc
    ts = torch.linspace(diff.T - 1, 0, steps, device=device).long()
    for i in range(steps):
        t = ts[i]; tb = t.repeat(B)
        v = model(x, tb, condB)
        x0 = diff.x0_from_v(x, v, tb) * oc
        a_t = diff.ab[t].sqrt(); s_t = (1 - diff.ab[t]).sqrt()
        eps = (x - a_t * x0) / s_t.clamp(min=1e-4)
        if i < steps - 1:
            t2 = ts[i + 1]; a2 = diff.ab[t2].sqrt(); s2 = (1 - diff.ab[t2]).sqrt()
            x = (a2 * x0 + s2 * eps) * oc
        else:
            x = x0
    return x


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    p.add_argument("--data_std", type=float, default=0.10628)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--cond_dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--min_snr", type=float, default=5.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--lags", type=lambda s: tuple(int(x) for x in s.split(",")), default=(13, 25))
    p.add_argument("--path_steps", type=lambda s: tuple(int(x) for x in s.split(","))
                   if "," in s else int(s), default=(120, 200))
    p.add_argument("--diag_every", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save_dir", default="Models/xattn")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None)
              and torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"device={device}  cross-attention conditional diffusion (anchor-free)  smoke={args.smoke}")

    train_ds = ConditionalOceanDataset(args.pickle, split=0, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=args.path_steps, deterministic=False)
    val_ds = ConditionalOceanDataset(args.pickle, split=1, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=90, deterministic=True)
    land = train_ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land
    ocean_t = torch.from_numpy(ocean_np); ocean_dev = ocean_t.to(device).float()[None, None]
    cond_ch = cond_channels(args.lags, has_bathy=getattr(train_ds, "has_bathy", False))
    print(f"cond_ch={cond_ch}  train={len(train_ds)}")

    model = XAttnUNet(in_ch=2, cond_ch=cond_ch, base_ch=args.base_ch, time_dim=args.time_dim,
                      out_ch=2, cond_dim=args.cond_dim, heads=args.heads).to(device)
    print(f"params={sum(p.numel() for p in model.parameters()):,}")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    diff = VDiffusion(T=args.T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True, pin_memory=(device == "cuda"))

    logf = open(os.path.join(args.save_dir, "xattn.log"), "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()

    epochs = 2 if args.smoke else args.epochs
    max_batches = 30 if args.smoke else 10 ** 9
    diag_every = 1 if args.smoke else args.diag_every

    for ep in range(epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            x0 = batch["target"].to(device) * ocean_dev            # anchor-free: x0 = truth
            cond = batch["cond"].to(device)                        # passed SEPARATELY
            B = x0.shape[0]
            t = torch.randint(0, diff.T, (B,), device=device)
            eps = torch.randn_like(x0) * ocean_dev
            xt, a, s = diff.q_sample(x0, t, eps)
            v_tgt = diff.v_target(x0, eps, a, s)
            v_hat = model(xt * ocean_dev, t, cond)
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
            xattn_diag(ema, val_ds, diff, ocean_np, ocean_t, device, args, log)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "epoch": ep,
                        "cond_ch": cond_ch, "kind": "xattn", "data_std": args.data_std,
                        "lags": args.lags, "args": vars(args)},
                       os.path.join(args.save_dir, "xattn_last.pt"))
    log("done."); logf.close()


@torch.no_grad()
def xattn_diag(ema, val_ds, diff, ocean_np, ocean_t, device, args, log):
    from scipy.ndimage import distance_transform_edt
    idxs = np.linspace(0, len(val_ds) - 1, 4 if args.smoke else 6).astype(int)
    rmse_ms, spread_ratio = [], []
    for j in idxs:
        b = val_ds[int(j)]
        target = b["target"].numpy(); pm = b["cond"].numpy()[2] > 0.5
        res = ddim_sample_xattn(ema, b["cond"].unsqueeze(0), ocean_t, diff, device,
                                n_draws=(4 if args.smoke else 8),
                                steps=(16 if args.smoke else 50), seed=int(j)).cpu().numpy()
        draws = [r * ocean_np[None] for r in res]
        mean = np.mean(draws, axis=0)
        rmse_ms.append(np.sqrt(((mean - target)[:, ocean_np] ** 2).mean()) * args.data_std)
        std = np.sqrt(np.stack(draws, 0).var(0).sum(0))
        dist = distance_transform_edt(~pm)
        near = ocean_np & (dist <= 5); far = ocean_np & (dist > 15)
        spread_ratio.append((std[far].mean() + EPS) / (std[near].mean() + EPS))
    r = float(np.mean(rmse_ms)); sr = float(np.mean(spread_ratio))
    log(f"  >> DIAG  ens-mean RMSE {r:.4f} m/s  spread(off/on)={sr:.2f}")


if __name__ == "__main__":
    main()
