"""
Prior-aware deterministic mean for CorrDiff.

VCNN (our current CorrDiff anchor) interpolates ONLY the instantaneous sparse
observations — it ignores the 13h/25h prior fields, which are the strongest signal we
have (adjacent-frame corr 0.907; same M2 tidal phase). This trains a UNet regressor that
predicts the dense current field from the FULL conditioning stack
    [sparse observations | 13h & 25h prior fields | geometry]
with masked MSE — i.e. the best deterministic (posterior-mean) guess, now using the
priors. Intended to REPLACE VCNN as CorrDiff's mean, raising far-field accuracy where
observations are absent but the prior is informative. The residual diffusion is then
retrained on  R = truth - prior_mean.

Reports val RMSE in m/s SIDE-BY-SIDE with VCNN so we can see immediately whether it is a
better anchor.

  /venv/main/bin/python "Conditional DDPM/train_prior_mean.py" --epochs 200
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
from baseline_adapters import VCNNAdapter

EPS = 1e-8


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    p.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    p.add_argument("--vcnn_module_dir", default="Models")
    p.add_argument("--data_std", type=float, default=0.10628)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--lags", type=lambda s: tuple(int(x) for x in s.split(",")),
                   default=(13, 25))
    p.add_argument("--path_steps", type=lambda s: tuple(int(x) for x in s.split(","))
                   if "," in s else int(s), default=(120, 200))
    p.add_argument("--diag_every", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save_dir", default="Models/prior_mean")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def masked_rmse_ms(pred, target, ocean_dev, data_std):
    """Physical (m/s) RMSE of a field vs target over ocean cells (per component)."""
    num = ((pred - target) ** 2 * ocean_dev).sum().item()
    den = (ocean_dev.sum().item() * pred.shape[0])
    return float(np.sqrt(num / den) * data_std)


def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None)
              and torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"device={device}  prior-aware MEAN regressor  smoke={args.smoke}")

    train_ds = ConditionalOceanDataset(args.pickle, split=0, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=args.path_steps,
        deterministic=False)
    val_ds = ConditionalOceanDataset(args.pickle, split=1, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=90, deterministic=True)
    land = train_ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land
    ocean_t = torch.from_numpy(ocean_np)
    cond_ch = cond_channels(args.lags, has_bathy=getattr(train_ds, "has_bathy", False))
    print(f"cond_ch={cond_ch}  train={len(train_ds)}  val={len(val_ds)}")

    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, args.data_std, device="cpu")
    model = UNet(in_ch=cond_ch, base_ch=args.base_ch, time_dim=args.time_dim,
                 out_ch=2).to(device)
    print(f"params={sum(p.numel() for p in model.parameters()):,}")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True,
                        pin_memory=(device == "cuda"))
    ocean_dev = ocean_t.to(device).float()[None, None]

    logf = open(os.path.join(args.save_dir, "prior_mean.log"), "a")
    def log(m): print(m); logf.write(m + "\n"); logf.flush()

    epochs = 2 if args.smoke else args.epochs
    max_batches = 30 if args.smoke else 10 ** 9
    diag_every = 1 if args.smoke else args.diag_every

    for ep in range(epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            cond = batch["cond"].to(device); target = batch["target"].to(device)
            B = cond.shape[0]
            tz = torch.zeros(B, device=device)                # deterministic: no time
            pred = model(cond, tz) * ocean_dev
            loss = ((pred - target) ** 2 * ocean_dev).sum() / (ocean_dev.sum() * B)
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
            val_diag(ema, val_ds, vcnn, ocean_np, ocean_dev, device, args, log)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "epoch": ep, "cond_ch": cond_ch, "data_std": args.data_std,
                        "lags": args.lags, "args": vars(args)},
                       os.path.join(args.save_dir, "prior_mean_last.pt"))
    log("done."); logf.close()


@torch.no_grad()
def val_diag(ema, val_ds, vcnn, ocean_np, ocean_dev, device, args, log):
    """Val RMSE (m/s) of the prior-aware mean vs VCNN on the SAME frames."""
    n = 6 if args.smoke else min(60, len(val_ds))
    idxs = np.linspace(0, len(val_ds) - 1, n).astype(int)
    pm_rmse, vcnn_rmse = [], []
    for j in idxs:
        b = val_ds[int(j)]
        cond = b["cond"].unsqueeze(0).to(device)
        target = b["target"].unsqueeze(0).to(device)
        pred = ema(cond, torch.zeros(1, device=device)) * ocean_dev
        pm_rmse.append(masked_rmse_ms(pred, target, ocean_dev, args.data_std))
        pmask = b["cond"].numpy()[2] > 0.5
        v = vcnn.predict(b["target"].numpy(), pmask, ocean_np)
        vt = torch.from_numpy(v).unsqueeze(0).to(device)
        vcnn_rmse.append(masked_rmse_ms(vt, target, ocean_dev, args.data_std))
    pr, vr = float(np.mean(pm_rmse)), float(np.mean(vcnn_rmse))
    verdict = "BETTER anchor than VCNN" if pr < vr - 1e-4 else "not beating VCNN yet"
    log(f"  >> VAL  prior-mean RMSE {pr:.4f} m/s  |  VCNN RMSE {vr:.4f} m/s  [{verdict}]")


if __name__ == "__main__":
    main()
