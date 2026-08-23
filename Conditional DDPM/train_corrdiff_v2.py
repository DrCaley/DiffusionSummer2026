"""
CorrDiff v2 — residual diffusion with (1) observation-noise augmentation and (2) a
distance-to-observation conditioning channel, and a switchable mean anchor (VCNN or the
prior-aware mean).

Motivation (from diagnostics):
  * noise sweep: the model over-fits noisy observations near the path (its near-path
    confidence assumes noise-free sensors). Training with sensor noise on the observations
    teaches it to distrust them -> robust + honest near-path uncertainty.
  * r-diagnostic: an explicit distance-to-nearest-observation map is the strongest cue for
    WHERE uncertainty should grow -> better spatial calibration.
  * a prior-aware mean (train_prior_mean.py) uses the 13h/25h priors VCNN ignores ->
    better far-field anchor. --mean_type prior loads it in place of VCNN.

Residual target stays  R = CLEAN_truth - mean(noisy observations)  so the model learns to
correct noise. cond_aug = [noisy cond | mean field (2) | distance channel (1)].

--noise_cond 1 additionally FEEDS the per-sample noise level to the model as a constant
conditioning channel (sigma/noise_max in [0,1]). The model then learns the posterior AS A
FUNCTION of sensor error, so at inference the channel is set to the deployed sensor's real
noise level ("sensor-error dial") — no retraining per sensor. This is the noise-level-adaptive
conditioning of Xie et al. (arXiv 2403.05245, MRI) / noise-aware sparse reconstruction
(Chen et al. 2026, STGPD), applied to the residual-diffusion setting.

  /venv/main/bin/python "Conditional DDPM/train_corrdiff_v2.py" --mean_type vcnn --epochs 300
  /venv/main/bin/python "Conditional DDPM/train_corrdiff_v2.py" --mean_type vcnn \
      --noise_max 0.10 --noise_cond 1 --epochs 200 --save_dir Models/corrdiff_sigma
"""
import argparse, math, os, sys, time, copy
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.ndimage import distance_transform_edt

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
from train_corrdiff import VDiffusion, ddim_sample_residual   # reuse validated diffusion

EPS = 1e-8


def dist_channel(pm, scale=20.0):
    """Normalized distance-to-observation map from a path mask (H,W) -> (H,W)."""
    return (distance_transform_edt(~pm) / scale).astype(np.float32)


class PriorMean:
    """Wraps the trained prior-aware mean regressor to predict the mean field from cond."""
    def __init__(self, ckpt, device):
        d = torch.load(ckpt, map_location=device, weights_only=False)
        a = d.get("args", {})
        self.net = UNet(in_ch=d["cond_ch"], base_ch=a.get("base_ch", 64),
                        time_dim=a.get("time_dim", 256), out_ch=2).to(device)
        self.net.load_state_dict(d.get("ema", d["model"])); self.net.eval()
        self.device = device

    @torch.no_grad()
    def predict_batch(self, cond_t, ocean_dev):
        B = cond_t.shape[0]
        return (self.net(cond_t.to(self.device), torch.zeros(B, device=self.device))
                * ocean_dev).cpu().numpy()


def build_batch(mean_kind, vcnn, prior_mean, target, cond, ocean_np, ocean_dev,
                S, noise_max, use_dist, rng, device):
    """Returns (resid_np, mean_np, noisy_cond_np, dist_np, sig_np). Noise applied at path
    cells; mean computed from the NOISY observations; residual is CLEAN_truth - mean.
    sig_np is the per-sample noise level as a constant map, normalized to [0,1] by
    noise_max — the --noise_cond conditioning channel ("sensor-error dial")."""
    B, _, H, W = target.shape
    noisy_target = target.copy()
    noisy_cond = cond.copy()
    dist_np = np.zeros((B, 1, H, W), np.float32)
    sig_np = np.zeros((B, 1, H, W), np.float32)
    for b in range(B):
        pm = cond[b, 2] > 0.5
        sig_frac = float(rng.uniform(0, noise_max))
        sigma = sig_frac * S
        if sigma > 0:
            nz = rng.normal(0, sigma, target[b].shape).astype(np.float32)
            noisy_target[b][:, pm] = target[b][:, pm] + nz[:, pm]
            noisy_cond[b, 0:2][:, pm] = noisy_target[b][:, pm]      # obs channels = noisy obs
        sig_np[b, 0] = sig_frac / (noise_max + EPS)
        if use_dist:
            dist_np[b, 0] = dist_channel(pm)
    if mean_kind == "prior":
        mean_np = prior_mean.predict_batch(torch.from_numpy(noisy_cond), ocean_dev)
    else:
        mean_np = np.zeros_like(target)
        for b in range(B):
            pm = cond[b, 2] > 0.5
            mean_np[b] = vcnn.predict(noisy_target[b], pm, ocean_np)
    resid = ((target - mean_np) * ocean_np[None, None]).astype(np.float32)   # CLEAN truth - mean
    return resid, mean_np.astype(np.float32), noisy_cond.astype(np.float32), dist_np, sig_np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    p.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    p.add_argument("--vcnn_module_dir", default="Models")
    p.add_argument("--mean_type", choices=["vcnn", "prior"], default="vcnn")
    p.add_argument("--prior_mean_ckpt", default="Models/prior_mean/prior_mean_last.pt")
    p.add_argument("--noise_max", type=float, default=0.3, help="max obs-noise as frac of signal std")
    p.add_argument("--init_from", default=None,
                   help="warm-start model+EMA from an existing corrdiff_v2 checkpoint. "
                        "Used to FINE-TUNE the released model on a new observation "
                        "process rather than retraining from scratch; the channel "
                        "layout must match exactly or loading is refused.")
    p.add_argument("--obs_timing", default="simultaneous",
                   choices=("simultaneous", "timed"),
                   help='"timed" samples each observation from the field at the '
                        "moment the robot reached that cell (0.628 cells/30 s), so "
                        "the field evolves under the vehicle as it does in reality. "
                        "The target stays the clean end-of-run frame. Adds no "
                        "channels and changes no architecture -- only the "
                        "observation values the model is trained to trust.")
    p.add_argument("--noise_cond", type=int, default=0,
                   help="1=feed the sampled noise level as a conditioning channel (sensor-error dial)")
    p.add_argument("--use_dist", type=int, default=1, help="1=append distance-to-obs channel")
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
    p.add_argument("--save_dir", default="Models/corrdiff_v2")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None)
              and torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    use_dist = bool(args.use_dist)
    noise_cond = bool(args.noise_cond)
    assert not (noise_cond and args.noise_max <= 0), "--noise_cond needs --noise_max > 0"
    print(f"device={device}  CorrDiff v2  obs_timing={args.obs_timing}  "
          f"mean={args.mean_type}  noise_max={args.noise_max}  "
          f"noise_cond={noise_cond}  dist={use_dist}  smoke={args.smoke}")

    train_ds = ConditionalOceanDataset(args.pickle, split=0, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=args.path_steps,
        deterministic=False, obs_timing=args.obs_timing)
    # Validation uses the SAME observation timing as training, otherwise val loss
    # would be measured on a different task than the one being optimised.
    val_ds = ConditionalOceanDataset(args.pickle, split=1, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=90,
        deterministic=True, obs_timing=args.obs_timing)
    land = train_ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land
    ocean_t = torch.from_numpy(ocean_np); ocean_dev = ocean_t.to(device).float()[None, None]
    cond_ch = cond_channels(args.lags, has_bathy=getattr(train_ds, "has_bathy", False))
    total_cond = (cond_ch + 2 + (1 if use_dist else 0)    # + mean field (2) + distance (1)
                  + (1 if noise_cond else 0))             # + noise-level channel (1)
    S = float(np.sqrt((train_ds.fields.cpu().numpy()[:, :, ocean_np] ** 2).mean()))
    print(f"cond_ch={cond_ch}  total_cond={total_cond}  signal_std={S:.4f}  train={len(train_ds)}")

    vcnn = VCNNAdapter(args.vcnn_ckpt, args.vcnn_module_dir, args.data_std, device="cpu")
    prior_mean = PriorMean(args.prior_mean_ckpt, device) if args.mean_type == "prior" else None
    model = UNet(in_ch=2 + total_cond, base_ch=args.base_ch, time_dim=args.time_dim, out_ch=2).to(device)
    print(f"params={sum(p.numel() for p in model.parameters()):,}")
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        for k, want in (("total_cond", total_cond), ("cond_ch", cond_ch),
                        ("use_dist", use_dist), ("noise_cond", noise_cond)):
            got = ck0.get(k)
            if got is not None and bool(got) != bool(want) and got != want:
                raise ValueError(
                    f"--init_from checkpoint has {k}={got}, this run builds {want}; "
                    f"refusing to load mismatched weights.")
        model.load_state_dict(ck0["ema"] if "ema" in ck0 else ck0["model"])
        print(f"warm-started from {args.init_from} "
              f"(epoch {ck0.get('epoch')}, obs_timing={ck0.get('obs_timing', 'simultaneous')})")

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    diff = VDiffusion(T=args.T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True, pin_memory=(device == "cuda"))
    rng = np.random.default_rng(0)

    logf = open(os.path.join(args.save_dir, "corrdiff_v2.log"), "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()

    epochs = 2 if args.smoke else args.epochs
    max_batches = 30 if args.smoke else 10 ** 9
    diag_every = 1 if args.smoke else args.diag_every

    for ep in range(epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            target = batch["target"].numpy(); cond = batch["cond"].numpy()
            resid_np, mean_np, ncond_np, dist_np, sig_np = build_batch(
                args.mean_type, vcnn, prior_mean, target, cond, ocean_np, ocean_dev,
                S, args.noise_max, use_dist, rng, device)
            x0 = torch.from_numpy(resid_np).to(device)
            parts = [torch.from_numpy(ncond_np).to(device), torch.from_numpy(mean_np).to(device)]
            if use_dist:
                parts.append(torch.from_numpy(dist_np).to(device))
            if noise_cond:
                parts.append(torch.from_numpy(sig_np).to(device))
            cond_aug = torch.cat(parts, dim=1)
            B = x0.shape[0]
            t = torch.randint(0, diff.T, (B,), device=device)
            eps = torch.randn_like(x0) * ocean_dev
            xt, a, s = diff.q_sample(x0, t, eps)
            v_tgt = diff.v_target(x0, eps, a, s)
            v_hat = model(torch.cat([xt * ocean_dev, cond_aug], dim=1), t)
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
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "epoch": ep,
                        "cond_ch": cond_ch, "total_cond": total_cond, "use_dist": use_dist,
                        "noise_cond": noise_cond, "mean_type": args.mean_type,
                        "obs_timing": args.obs_timing,
                        "noise_max": args.noise_max, "data_std": args.data_std,
                        "lags": args.lags, "args": vars(args)},
                       os.path.join(args.save_dir, "corrdiff_v2_last.pt"))
            log(f"  >> saved epoch {ep}")
    log("done."); logf.close()


if __name__ == "__main__":
    main()
