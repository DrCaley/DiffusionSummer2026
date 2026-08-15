"""
EDM go/no-go: does the Karras (2022) parameterization stop MAGNITUDE COLLAPSE
in the single conditional stream-function model?

Background: the DDPM x0/v stream-function models represent full magnitude under
teacher forcing (~87%) but the SAMPLING trajectory collapses (per-draw std decays
0.96 -> ~0.40) -> which is exactly why the two-head magnitude stack exists. EDM's
noise-level distribution + preconditioning + Heun ODE sampler are designed so the
denoised estimate drives the trajectory properly. This script tests, cheaply,
whether that fixes the collapse. GO if sampled per-draw std-ratio holds ~0.9;
NO-GO if it still craters to ~0.4 (=> keep/simplify the two-head as the fallback).

Design: standard EDM (Karras Table 1) wrapping StreamFunctionUNet as the network F.
Isotropic Gaussian noise (masked to ocean); the div-free property is restored by a
final Leray projection at sample time (by-construction curl-only output is a v2 if
this GOes). One model, one loss — the whole point is defensibility.

  D(x;sigma) = c_skip*x + c_out * F( c_in*x ; c_noise, cond )
  c_skip = sd^2/(sig^2+sd^2)  c_out = sig*sd/sqrt(sig^2+sd^2)
  c_in = 1/sqrt(sig^2+sd^2)   c_noise = ln(sig)/4
  loss  = E[ (1/c_out^2) * ||D(x0+sig*eps) - x0||^2_ocean ]
  train sigma ~ exp(N(P_mean,P_std));  sample: Heun, sigma_max->sigma_min, rho=7

Usage (on the GPU box, from repo root):
  /venv/main/bin/python "Conditional DDPM/train_edm.py" --smoke      # 60s sanity
  /venv/main/bin/python "Conditional DDPM/train_edm.py" --epochs 120 \
      --pickle Datasets/pickles/data_divfree_chrono.pickle --save_dir Models/edm
"""
import argparse, copy, math, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, ".."))
for _p in [_root, os.path.join(_root, "Utils"), os.path.join(_root, "utils"),
           os.path.join(_root, "DDPM", "model"), _here]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from cond_dataset import ConditionalOceanDataset, cond_channels
from model import StreamFunctionUNet
from div_free_noise import divergence_free_noise


def make_noise_fn(spectral_filter=None):
    """Unit-std DIVERGENCE-FREE noise (same generator the coupled diffusion uses).
    Keeping the noise div-free means x_sigma = x0 + sigma*n is div-free (x0 is), so
    D = c_skip*x + c_out*curl(psi) stays EXACTLY div-free — the v1 bug was feeding
    isotropic noise into a curl-parameterized model (=> non-div-free, noisy fields)."""
    def nf(shape, device):
        return divergence_free_noise(tuple(shape), device=str(device),
                                     spectral_filter=spectral_filter)
    return nf


# --------------------------------------------------------------------------- #
# EDM preconditioning
# --------------------------------------------------------------------------- #
def edm_coeffs(sigma, sigma_data):
    """sigma: (B,1,1,1). Returns c_skip, c_out, c_in (same shape) + c_noise (B,)."""
    s2 = sigma ** 2 + sigma_data ** 2
    c_skip = sigma_data ** 2 / s2
    c_out = sigma * sigma_data / s2.sqrt()
    c_in = 1.0 / s2.sqrt()
    c_noise = (sigma.reshape(-1).clamp(min=1e-20)).log() / 4.0
    return c_skip, c_out, c_in, c_noise


def denoise(model, x, sigma, sigma_data, cond, ocean):
    """EDM denoiser D(x;sigma); ocean-masks the output. x: (B,2,H,W)."""
    c_skip, c_out, c_in, c_noise = edm_coeffs(sigma, sigma_data)
    F = model(c_in * x, c_noise, cond)          # StreamFunctionUNet -> curl(psi)
    D = c_skip * x + c_out * F
    return D * ocean


# --------------------------------------------------------------------------- #
# Heun sampler (EDM Alg. 2) + magnitude-collapse diagnostic
# --------------------------------------------------------------------------- #
@torch.no_grad()
def edm_sample(model, cond, ocean, sigma_data, device, noise_fn, n_draws=8,
               steps=32, sigma_min=0.002, sigma_max=80.0, rho=7.0, seed=0):
    """Sample n_draws fields for ONE conditioning stack. Returns (n_draws,2,H,W).
    Deterministic Heun ODE; div-free noise only at init -> whole trajectory div-free."""
    B = n_draws
    H, W = ocean.shape[-2:]
    condB = cond.expand(B, -1, -1, -1).to(device)
    oc = ocean.to(device).float()
    i = torch.arange(steps, device=device)
    t = (sigma_max ** (1 / rho) + i / (steps - 1) *
         (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t = torch.cat([t, t.new_zeros(1)])          # append sigma=0
    torch.manual_seed(seed)                     # reproducible div-free init noise
    x = noise_fn((B, 2, H, W), device).to(device) * t[0] * oc
    for k in range(steps):
        s = t[k].reshape(1, 1, 1, 1).expand(B, 1, 1, 1)
        d = (x - denoise(model, x, s, sigma_data, condB, oc)) / t[k]
        x_next = x + (t[k + 1] - t[k]) * d
        if t[k + 1] > 0:                         # Heun 2nd-order correction
            s2 = t[k + 1].reshape(1, 1, 1, 1).expand(B, 1, 1, 1)
            d2 = (x_next - denoise(model, x_next, s2, sigma_data, condB, oc)) / t[k + 1]
            x_next = x + (t[k + 1] - t[k]) * 0.5 * (d + d2)
        x = x_next * oc
    return x


@torch.no_grad()
def magnitude_diagnostic(model, val_ds, ocean, sigma_data, device, noise_fn,
                         n_frames=6, n_draws=8, steps=32):
    """GO/NO-GO metric: mean over frames of (per-draw field std / GT std) on ocean.
    ~0.9 = magnitude healthy (GO); ~0.4 = collapsed (NO-GO). NOTE: necessary but not
    sufficient — an over-dispersed/noisy model also passes; confirm with the harness."""
    oc_np = ocean.cpu().numpy().astype(bool)
    ratios = []
    idxs = np.linspace(0, len(val_ds) - 1, n_frames).astype(int)
    for j in idxs:
        b = val_ds[int(j)]
        cond = b["cond"].unsqueeze(0)
        gt = b["target"].numpy()
        gt_std = gt[:, oc_np].std() + 1e-8
        draws = edm_sample(model, cond, ocean, sigma_data, device, noise_fn,
                           n_draws=n_draws, steps=steps, seed=int(j)).cpu().numpy()
        per_draw = [d[:, oc_np].std() for d in draws]
        ratios.append(float(np.mean(per_draw)) / gt_std)
    return float(np.mean(ratios)), float(np.std(ratios))


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="Datasets/pickles/data_divfree_chrono.pickle")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--lags", type=lambda s: tuple(int(x) for x in s.split(",")),
                   default=(13, 25))
    p.add_argument("--path_steps", type=lambda s: tuple(int(x) for x in s.split(","))
                   if "," in s else int(s), default=(120, 200))
    p.add_argument("--straight_bias", type=float, default=0.75)
    p.add_argument("--sigma_data", type=float, default=-1.0,
                   help="<=0 => measure from train split ocean std")
    p.add_argument("--p_mean", type=float, default=-1.2)
    p.add_argument("--p_std", type=float, default=1.2)
    p.add_argument("--lambda_angle", type=float, default=0.0,
                   help="optional scale-invariant angle loss on the denoised x0")
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--diag_every", type=int, default=10)
    p.add_argument("--sample_steps", type=int, default=32)
    p.add_argument("--save_dir", default="Models/edm")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true",
                   help="tiny run: 2 epochs, 40 batches, quick diagnostic")
    return p.parse_args()


def angle_loss(pred, tgt, ocean, eps=1e-6):
    """1 - mean cosine similarity over ocean cells (scale-invariant direction).
    eps INSIDE the sqrt: sqrt(x)+eps has an infinite gradient at x=0 (NaNs the
    backward pass on near-zero cells); sqrt(x+eps) is smooth everywhere."""
    o = ocean
    pu, pv = pred[:, 0][:, o], pred[:, 1][:, o]
    tu, tv = tgt[:, 0][:, o], tgt[:, 1][:, o]
    pn = (pu ** 2 + pv ** 2 + eps).sqrt()
    tn = (tu ** 2 + tv ** 2 + eps).sqrt()
    cos = ((pu * tu + pv * tv) / (pn * tn)).clamp(-1, 1)
    return (1.0 - cos).mean()


def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None)
              and torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"device={device}  EDM go/no-go  smoke={args.smoke}")

    _, data_std = ConditionalOceanDataset.compute_stats(args.pickle, split=0)
    print(f"std-only normalization: data_std={data_std:.5f}")

    train_ds = ConditionalOceanDataset(
        args.pickle, split=0, lags=args.lags, data_mean=0.0, data_std=data_std,
        path_steps=args.path_steps, deterministic=False, straight_bias=args.straight_bias)
    val_ds = ConditionalOceanDataset(
        args.pickle, split=1, lags=args.lags, data_mean=0.0, data_std=data_std,
        path_steps=args.path_steps, deterministic=True, straight_bias=args.straight_bias)

    land = train_ds.land_mask.to(device)                 # (H,W) bool, True=land
    ocean = (~land).float()[None, None]                  # (1,1,H,W)
    ocean_hw = (~land)
    cond_ch = cond_channels(args.lags, has_bathy=getattr(train_ds, "has_bathy", False))
    print(f"cond_ch={cond_ch}  train={len(train_ds)}  val={len(val_ds)}")

    # sigma_data: std of the (already std-normalized) ocean data ~ 1.0; measure to be safe
    if args.sigma_data > 0:
        sigma_data = args.sigma_data
    else:
        s = train_ds[0]["target"].numpy()
        sigma_data = float(np.std(s[:, ocean_hw.cpu().numpy()]))
        sigma_data = max(sigma_data, 0.3)
    print(f"sigma_data={sigma_data:.4f}  P_mean={args.p_mean} P_std={args.p_std}")

    model = StreamFunctionUNet(in_ch=2, base_ch=args.base_ch,
                               time_dim=args.time_dim, cond_ch=cond_ch).to(device)
    print(f"params={sum(p.numel() for p in model.parameters()):,}")
    noise_fn = make_noise_fn(spectral_filter=None)   # div-free (matches coupled recipe)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, pin_memory=(device == "cuda"),
                        drop_last=True)

    log_path = os.path.join(args.save_dir, "edm_train.log")
    logf = open(log_path, "a")

    def log(msg):
        print(msg); logf.write(msg + "\n"); logf.flush()

    max_batches = 40 if args.smoke else 10 ** 9
    epochs = 2 if args.smoke else args.epochs
    diag_every = 1 if args.smoke else args.diag_every

    step = 0
    for ep in range(epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            x0 = batch["target"].to(device) * ocean
            cond = batch["cond"].to(device)
            B = x0.shape[0]
            ln_sigma = args.p_mean + args.p_std * torch.randn(B, device=device)
            sigma = ln_sigma.exp().reshape(B, 1, 1, 1)
            eps = noise_fn(tuple(x0.shape), device) * ocean   # div-free noise
            x_sig = x0 + sigma * eps
            D = denoise(model, x_sig, sigma, sigma_data, cond, ocean)
            _, c_out, _, _ = edm_coeffs(sigma, sigma_data)
            w = 1.0 / (c_out ** 2)                        # lambda(sigma) = 1/c_out^2
            loss = (w * (D - x0) ** 2 * ocean).sum() / (ocean.sum() * B)
            if args.lambda_angle > 0:
                loss = loss + args.lambda_angle * angle_loss(D, x0, ocean_hw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                d = args.ema_decay
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm, alpha=1 - d)
            run += loss.item(); nb += 1; step += 1
        log(f"epoch {ep:3d}  loss {run/max(nb,1):.5f}  ({time.time()-t0:.0f}s, {nb} batches)")

        if (ep + 1) % diag_every == 0 or ep == epochs - 1:
            ratio, rstd = magnitude_diagnostic(
                ema, val_ds, (~land), sigma_data, device, noise_fn,
                n_frames=(3 if args.smoke else 6),
                n_draws=(4 if args.smoke else 8),
                steps=(16 if args.smoke else args.sample_steps))
            verdict = ("GO (magnitude healthy)" if ratio >= 0.75
                       else "NO-GO (collapse)" if ratio <= 0.55 else "marginal")
            log(f"  >> MAGNITUDE std-ratio = {ratio:.3f} ± {rstd:.3f}   [{verdict}]")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "epoch": ep, "sigma_data": sigma_data, "data_std": data_std,
                        "lags": args.lags, "cond_ch": cond_ch, "mag_ratio": ratio,
                        "args": vars(args)},
                       os.path.join(args.save_dir, "edm_last.pt"))
    log("done.")
    logf.close()


if __name__ == "__main__":
    main()
