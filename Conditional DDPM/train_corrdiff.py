"""
CorrDiff (Mardani et al., Comm. Earth & Env. 2025) for sparse ocean-current fields —
the fully-trained version of the `vcnn_centered` hybrid.

Instead of borrowing the coupled model's anomaly as a proxy residual, we train a
diffusion model to generate the RESIDUAL directly:

    R = truth - VCNN_prediction        (general 2-channel field; NOT div-free)

conditioned on [observation channels | temporal priors | geometry | VCNN field].
At inference the ensemble is  VCNN_prediction + {sampled residuals} : an accurate
deterministic mean plus a learned, calibrated distribution of corrections. The
diffusion's job is ONLY to model the residual distribution (uncertainty + fine
structure) — VCNN owns the accuracy — so near the path R is small/tight and far
from it R is large/diverse.

Design choices (for an unattended overnight run):
  * general UNet, 2-channel output (residual is not div-free) — NOT stream-function.
  * standard Gaussian noise (residual has divergence).
  * v-prediction + Min-SNR-gamma weighting: the parameterization we validated holds
    magnitude and conditions well, so sampled residuals stay DIVERSE (don't collapse
    to zero = no uncertainty). This is the main risk this recipe guards against.
  * VCNN runs per-sample on the fly (cheap Voronoi + tiny CNN).

Diagnostic each checkpoint: sample residuals for val frames, form VCNN+residual
ensembles, and report (a) ensemble-mean RMSE (should ~= VCNN), (b) mean off-path
spread / on-path spread (>1 means uncertainty correctly grows off-path; ~1 or a
collapsing spread = trouble).

  /venv/main/bin/python "Conditional DDPM/train_corrdiff.py" --epochs 300 --smoke
"""
import argparse, math, os, sys, time, copy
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


# --------------------------------------------------------------------------- #
# cosine schedule + v-prediction helpers
# --------------------------------------------------------------------------- #
def cosine_alpha_bar(T, s=0.008):
    t = torch.linspace(0, T, T + 1) / T
    ab = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (ab / ab[0])[1:]                       # (T,)  alpha_bar_t, t=1..T


class VDiffusion:
    def __init__(self, T=1000, device="cpu"):
        self.T = T
        self.ab = cosine_alpha_bar(T).to(device)  # (T,)
        self.device = device

    def q_sample(self, x0, t, eps):
        a = self.ab[t].sqrt().view(-1, 1, 1, 1)
        s = (1 - self.ab[t]).sqrt().view(-1, 1, 1, 1)
        return a * x0 + s * eps, a, s

    def v_target(self, x0, eps, a, s):
        return a * eps - s * x0

    def x0_from_v(self, xt, v, t):
        a = self.ab[t].sqrt().view(-1, 1, 1, 1)
        s = (1 - self.ab[t]).sqrt().view(-1, 1, 1, 1)
        return a * xt - s * v

    def minsnr_w(self, t, gamma=5.0):
        snr = self.ab[t] / (1 - self.ab[t])       # (B,)
        return (snr.clamp(max=gamma) / (snr + 1)).view(-1, 1, 1, 1)


@torch.no_grad()
def ddim_sample_residual(model, cond_aug, ocean_t, diff, device, n_draws=8,
                         steps=50, seed=0):
    """Sample n_draws residuals for ONE conditioning stack (cond_aug already
    includes the VCNN field). Returns (n_draws, 2, H, W)."""
    B = n_draws
    H, W = ocean_t.shape[-2:]
    condB = cond_aug.expand(B, -1, -1, -1).to(device)
    oc = ocean_t.to(device).float()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(B, 2, H, W, generator=g, device=device) * oc
    ts = torch.linspace(diff.T - 1, 0, steps, device=device).long()
    for i in range(steps):
        t = ts[i]
        tb = t.repeat(B)
        v = model(torch.cat([x, condB], dim=1), tb)
        x0 = diff.x0_from_v(x, v, tb) * oc
        a_t = diff.ab[t].sqrt(); s_t = (1 - diff.ab[t]).sqrt()
        eps = (x - a_t * x0) / s_t.clamp(min=1e-4)
        if i < steps - 1:
            t2 = ts[i + 1]
            a2 = diff.ab[t2].sqrt(); s2 = (1 - diff.ab[t2]).sqrt()
            x = (a2 * x0 + s2 * eps) * oc
        else:
            x = x0
    return x


# --------------------------------------------------------------------------- #
def vcnn_residual_batch(vcnn, target, cond, ocean_np, data_std):
    """Per-sample VCNN prediction -> residual R = target - VCNN, and the VCNN field
    to append to the conditioning. target/cond: (B,2,H,W)/(B,C,H,W) numpy."""
    B = target.shape[0]
    v_all = np.zeros_like(target)
    for b in range(B):
        pm = cond[b, 2] > 0.5                      # obs path_mask channel
        v_all[b] = vcnn.predict(target[b], pm, ocean_np)
    resid = ((target - v_all) * ocean_np[None, None]).astype(np.float32)
    return resid, v_all.astype(np.float32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    p.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    p.add_argument("--vcnn_module_dir", default="Models")
    p.add_argument("--data_std", type=float, default=0.10628)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--min_snr", type=float, default=5.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--lags", type=lambda s: tuple(int(x) for x in s.split(",")),
                   default=(13, 25))
    p.add_argument("--path_steps", type=lambda s: tuple(int(x) for x in s.split(","))
                   if "," in s else int(s), default=(120, 200))
    p.add_argument("--diag_every", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save_dir", default="Models/corrdiff")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None)
              and torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"device={device}  CorrDiff (residual v-prediction)  smoke={args.smoke}")

    train_ds = ConditionalOceanDataset(args.pickle, split=0, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=args.path_steps,
        deterministic=False)
    val_ds = ConditionalOceanDataset(args.pickle, split=1, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=90, deterministic=True)
    land = train_ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land
    ocean_t = torch.from_numpy(ocean_np)
    cond_ch = cond_channels(args.lags, has_bathy=getattr(train_ds, "has_bathy", False))
    total_cond = cond_ch + 2                        # + VCNN field (2 ch)
    print(f"cond_ch={cond_ch} (+2 VCNN = {total_cond})  train={len(train_ds)}")

    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, args.data_std, device="cpu")
    model = UNet(in_ch=2 + total_cond, base_ch=args.base_ch,
                 time_dim=args.time_dim, out_ch=2).to(device)
    print(f"params={sum(p.numel() for p in model.parameters()):,}")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    diff = VDiffusion(T=args.T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True,
                        pin_memory=(device == "cuda"))
    ocean_dev = ocean_t.to(device).float()[None, None]

    logf = open(os.path.join(args.save_dir, "corrdiff.log"), "a")
    def log(m): print(m); logf.write(m + "\n"); logf.flush()

    epochs = 2 if args.smoke else args.epochs
    max_batches = 30 if args.smoke else 10 ** 9
    diag_every = 1 if args.smoke else args.diag_every

    for ep in range(epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            target = batch["target"].numpy(); cond = batch["cond"].numpy()
            resid_np, vpred_np = vcnn_residual_batch(vcnn, target, cond, ocean_np, args.data_std)
            x0 = torch.from_numpy(resid_np).to(device)
            cond_aug = torch.cat([batch["cond"].to(device),
                                  torch.from_numpy(vpred_np).to(device)], dim=1)
            B = x0.shape[0]
            t = torch.randint(0, diff.T, (B,), device=device)
            eps = torch.randn_like(x0) * ocean_dev
            xt, a, s = diff.q_sample(x0, t, eps)
            v_tgt = diff.v_target(x0, eps, a, s)
            v_hat = model(torch.cat([xt * ocean_dev, cond_aug], dim=1), t)
            w = diff.minsnr_w(t, args.min_snr)
            loss = (w * (v_hat - v_tgt) ** 2 * ocean_dev).sum() / (ocean_dev.sum() * B)
            if not torch.isfinite(loss):        # unattended-run safety: skip bad step
                continue
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm_ in zip(ema.parameters(), model.parameters()):
                    pe.mul_(args.ema_decay).add_(pm_, alpha=1 - args.ema_decay)
            run += loss.item(); nb += 1
        log(f"epoch {ep:3d}  loss {run/max(nb,1):.5f}  ({time.time()-t0:.0f}s, {nb} batches)")

        if (ep + 1) % diag_every == 0 or ep == epochs - 1:
            diagnostic(ema, val_ds, vcnn, diff, ocean_np, ocean_t, cond_ch, device, args, log)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "epoch": ep, "cond_ch": cond_ch, "total_cond": total_cond,
                        "data_std": args.data_std, "lags": args.lags,
                        "args": vars(args)}, os.path.join(args.save_dir, "corrdiff_last.pt"))
    log("done."); logf.close()


@torch.no_grad()
def diagnostic(ema, val_ds, vcnn, diff, ocean_np, ocean_t, cond_ch, device, args, log):
    from scipy.ndimage import distance_transform_edt
    idxs = np.linspace(0, len(val_ds) - 1, 4 if args.smoke else 6).astype(int)
    rmse_mean, spread_ratio = [], []
    for j in idxs:
        b = val_ds[int(j)]
        target = b["target"].numpy(); cond = b["cond"].numpy()
        pm = cond[2] > 0.5
        v_pred = vcnn.predict(target, pm, ocean_np)
        cond_aug = torch.cat([b["cond"], torch.from_numpy(v_pred)], dim=0).unsqueeze(0)
        res = ddim_sample_residual(ema, cond_aug, ocean_t, diff, device,
                                   n_draws=(4 if args.smoke else 8),
                                   steps=(16 if args.smoke else 50), seed=int(j)).cpu().numpy()
        draws = [(v_pred + r) for r in res]                 # VCNN + residual ensemble
        mean = np.mean(draws, axis=0)
        trms = np.sqrt((target[:, ocean_np] ** 2).sum(0).mean()) + EPS
        rmse_mean.append(100 * np.sqrt(((mean - target)[:, ocean_np] ** 2).sum(0).mean()) / trms)
        # spread off-path vs on-path
        std = np.sqrt(np.stack(draws, 0).var(0).sum(0))     # (H,W)
        dist = distance_transform_edt(~pm)
        near = ocean_np & (dist <= 5); far = ocean_np & (dist > 15)
        sr = (std[far].mean() + EPS) / (std[near].mean() + EPS)
        spread_ratio.append(sr)
    rmse = float(np.mean(rmse_mean)); sr = float(np.mean(spread_ratio))
    verdict = ("GOOD (accurate mean + off-path uncertainty)" if sr > 1.15 and rmse < 75
               else "spread not growing off-path" if sr <= 1.05 else "ok")
    log(f"  >> DIAG  mean-RMSE {rmse:.0f}%  spread(off/on)={sr:.2f}  [{verdict}]")


if __name__ == "__main__":
    main()
