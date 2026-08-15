"""
CorrDiff v3 — ANALOG-RESIDUAL training (professor's idea): distribution-matched targets.

Identical to our best residual config (train_corrdiff_v2 --mean_type vcnn --use_dist 1
--noise_max 0, i.e. `corrdiff_dist`) EXCEPT the training target. With probability
--analog_p, the residual target is taken from an ANALOG frame instead of the realized one:

    standard:  R = field_f      - VCNN(obs_f)      (the single realized residual)
    analog  :  R = field_analog - VCNN(obs_f)      (a *different plausible* field under
                                                    similar conditioning, recentered on
                                                    OUR anchor)

Across training this replaces the point target with samples from the EMPIRICAL conditional
distribution p(field | priors ~ priors_f) — the dataset's own uncertainty distribution — so
the model is explicitly taught the conditional SPREAD rather than relying on it emerging
from generalization. Mixture (analog_p < 1) keeps the mean anchored; pure analog targets
would over-widen (analogs are imperfect matches). Analog tables from precompute_analogs.py.

Validation must use TRUTH-based metrics (energy/CRPS/rank-histogram/coverage): the r_*
analog-spread correlations are partially trained-for under this scheme (disclosed).

  /venv/main/bin/python "Conditional DDPM/train_corrdiff_v3.py" --analog_p 0.5 --epochs 250
"""
import argparse, os, sys, time, copy
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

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
from train_corrdiff import VDiffusion
from train_corrdiff_v2 import dist_channel

EPS = 1e-8


class WithFrameIdx(Dataset):
    """Wraps ConditionalOceanDataset to also return the absolute source-frame index."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        d = self.ds[i]
        d["fidx"] = int(self.ds.valid[i])
        return d


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="Datasets/pickles/data_raw_chrono.pickle")
    p.add_argument("--vcnn_ckpt", default="Models/vcnn_weights.pt")
    p.add_argument("--vcnn_module_dir", default="Models")
    p.add_argument("--analog_table", default="Models/analogs_train.npz")
    p.add_argument("--analog_p", type=float, default=0.5,
                   help="prob a sample's target is an analog residual (0=plain corrdiff_dist)")
    p.add_argument("--analog_k", type=int, default=32, help="use first k analogs of the table")
    p.add_argument("--analog_weighting", choices=["uniform", "kernel"], default="uniform",
                   help="kernel = Gaussian similarity weights (self-tuning bandwidth) — removes "
                        "the hard-cutoff/uniform arbitrariness of top-k analog selection")
    p.add_argument("--data_std", type=float, default=0.10628)
    p.add_argument("--epochs", type=int, default=250)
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
    p.add_argument("--save_dir", default="Models/corrdiff_v3")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None)
              and torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"device={device}  CorrDiff v3 (analog-residual, p={args.analog_p})  smoke={args.smoke}")

    base_ds = ConditionalOceanDataset(args.pickle, split=0, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=args.path_steps, deterministic=False)
    val_ds = ConditionalOceanDataset(args.pickle, split=1, lags=args.lags,
        data_mean=0.0, data_std=args.data_std, path_steps=90, deterministic=True)
    train_ds = WithFrameIdx(base_ds)
    land = base_ds.land_mask.cpu().numpy().astype(bool); ocean_np = ~land
    ocean_t = torch.from_numpy(ocean_np); ocean_dev = ocean_t.to(device).float()[None, None]
    cond_ch = cond_channels(args.lags, has_bathy=getattr(base_ds, "has_bathy", False))
    total_cond = cond_ch + 2 + 1                     # + VCNN mean (2) + distance (1)
    fields = base_ds.fields                          # normalized, land-zeroed (N,2,H,W)

    tab = np.load(args.analog_table)
    # materialize ONCE: indexing the NpzFile inside a loop re-reads the whole array each
    # time, and every [i] slice pins its own full base array (~34 GB across 11.6k frames)
    assert args.analog_k <= int(tab["k"]), \
        f"--analog_k {args.analog_k} exceeds table k={int(tab['k'])} — rebuild table"
    _frames = np.asarray(tab["frames"])
    _analogs = np.asarray(tab["analogs"])[:, :args.analog_k]
    if args.analog_weighting == "kernel":
        assert "dists" in tab.files, "table lacks distances — regenerate with precompute_analogs.py"
        # table stores SQUARED L2 — sqrt so the kernel is the documented Gaussian in r
        _d = np.sqrt(np.clip(np.asarray(tab["dists"])[:, :args.analog_k].astype(np.float64), 0, None))
        h = np.median(_d, axis=1, keepdims=True) + 1e-12    # per-frame self-tuning bandwidth
        _w = np.exp(-0.5 * (_d / h) ** 2); _w /= _w.sum(axis=1, keepdims=True)
    else:
        _w = np.full(_analogs.shape, 1.0 / _analogs.shape[1])
    analog_of = {int(f): _analogs[i] for i, f in enumerate(_frames)}
    weight_of = {int(f): _w[i] for i, f in enumerate(_frames)}
    assert int(tab["guard"]) >= 48, "analog table built with too-small temporal guard"
    missing = set(int(f) for f in base_ds.valid) - set(analog_of)
    assert not missing, f"analog table missing {len(missing)} training frames — rebuild table"
    print(f"cond_ch={cond_ch} total_cond={total_cond}  train={len(train_ds)}  "
          f"analog table: {len(analog_of)} frames x k={int(tab['k'])}")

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
                        num_workers=args.workers, drop_last=True, pin_memory=(device == "cuda"))
    rng = np.random.default_rng(0)

    logf = open(os.path.join(args.save_dir, "corrdiff_v3.log"), "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()

    epochs = 2 if args.smoke else args.epochs
    max_batches = 30 if args.smoke else 10 ** 9
    diag_every = 1 if args.smoke else args.diag_every

    for ep in range(epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0; n_analog = 0; n_tot = 0
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            target = batch["target"].numpy(); cond = batch["cond"].numpy()
            fidx = batch["fidx"].numpy()
            B = target.shape[0]
            # per-sample VCNN anchor from the CURRENT observations
            v_all = np.zeros_like(target)
            x0_np = np.zeros_like(target)
            dist_np = np.zeros((B, 1) + target.shape[2:], np.float32)
            for b in range(B):
                pm = cond[b, 2] > 0.5
                v_all[b] = vcnn.predict(target[b], pm, ocean_np)
                dist_np[b, 0] = dist_channel(pm)
                if rng.random() < args.analog_p:            # ANALOG residual target
                    fi = int(fidx[b])
                    g = int(rng.choice(analog_of[fi], p=weight_of[fi]))
                    x0_np[b] = (fields[g].numpy() - v_all[b])
                    n_analog += 1
                else:                                       # realized residual target
                    x0_np[b] = (target[b] - v_all[b])
                n_tot += 1
            x0 = torch.from_numpy((x0_np * ocean_np[None, None]).astype(np.float32)).to(device)
            cond_aug = torch.cat([batch["cond"].to(device),
                                  torch.from_numpy(v_all.astype(np.float32)).to(device),
                                  torch.from_numpy(dist_np).to(device)], dim=1)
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
        log(f"epoch {ep:3d}  loss {run/max(nb,1):.5f}  analog_frac {n_analog/max(n_tot,1):.2f}  "
            f"({time.time()-t0:.0f}s, {nb} batches)")

        if (ep + 1) % diag_every == 0 or ep == epochs - 1:
            v3_diag(ema, val_ds, vcnn, diff, ocean_np, ocean_t, device, args, log)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "epoch": ep,
                        "cond_ch": cond_ch, "total_cond": total_cond, "use_dist": True,
                        "mean_type": "vcnn", "noise_max": 0.0, "analog_p": args.analog_p,
                        "analog_k": args.analog_k, "analog_weighting": args.analog_weighting,
                        "data_std": args.data_std, "lags": args.lags, "args": vars(args)},
                       os.path.join(args.save_dir, "corrdiff_v3_last.pt"))
    log("done."); logf.close()


@torch.no_grad()
def v3_diag(ema, val_ds, vcnn, diff, ocean_np, ocean_t, device, args, log):
    from scipy.ndimage import distance_transform_edt
    from train_corrdiff import ddim_sample_residual
    idxs = np.linspace(0, len(val_ds) - 1, 4 if args.smoke else 6).astype(int)
    rmse_ms, spread_ratio = [], []
    for j in idxs:
        b = val_ds[int(j)]
        target = b["target"].numpy(); pm = b["cond"].numpy()[2] > 0.5
        v_pred = vcnn.predict(target, pm, ocean_np)
        cond_aug = torch.cat([b["cond"], torch.from_numpy(v_pred),
                              torch.from_numpy(dist_channel(pm)[None])], dim=0).unsqueeze(0)
        res = ddim_sample_residual(ema, cond_aug, ocean_t, diff, device,
                                   n_draws=(4 if args.smoke else 8),
                                   steps=(16 if args.smoke else 50), seed=int(j)).cpu().numpy()
        draws = [(v_pred + r) * ocean_np[None] for r in res]
        mean = np.mean(draws, axis=0)
        rmse_ms.append(np.sqrt(((mean - target)[:, ocean_np] ** 2).mean()) * args.data_std)
        std = np.sqrt(np.stack(draws, 0).var(0).sum(0))
        dist = distance_transform_edt(~pm)
        near = ocean_np & (dist <= 5); far = ocean_np & (dist > 15)
        spread_ratio.append((std[far].mean() + EPS) / (std[near].mean() + EPS))
    log(f"  >> DIAG  ens-mean RMSE {np.mean(rmse_ms):.4f} m/s  "
        f"spread(off/on)={np.mean(spread_ratio):.2f}")


if __name__ == "__main__":
    main()
