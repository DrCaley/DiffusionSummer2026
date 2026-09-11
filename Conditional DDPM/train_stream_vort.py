"""Controlled vorticity-term fine-tune for the Stream direction network.

Two arms differing ONLY in --lambda_vort, so the term is isolated from the
effect of training longer. Both arms must see byte-identical batches: the
dataset is index-seeded (deterministic=True), the loader order is fixed by a
seeded generator, and the global RNG is re-seeded identically, so the timestep
and noise draws match step for step. Verify with --verify_determinism.

The shipped Stream checkpoint was trained with the spread term, which lives in
a loss variant that has no vorticity term. Both arms here therefore run with
the spread term OFF -- equally, so the vorticity contrast is still clean, but
these checkpoints are not the shipped configuration.

Usage:
    python "Conditional DDPM/train_stream_vort.py" \
        --pickle Datasets/pickles/data_divfree_chrono.pickle \
        --init  <shipped stream_dir_weights.pt> \
        --lambda_vort 0.0 --steps 3000 --out Models/stream_vort_lam0.pt
"""

import argparse
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.normpath(os.path.join(_here, ".."))
for _p in [_root, os.path.join(_root, "Utils"), os.path.join(_root, "utils"),
           os.path.join(_root, "DDPM", "model"), _here]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from cond_dataset import ConditionalOceanDataset, cond_channels
from diffusion    import DDPM
from model        import StreamFunctionUNet, UNet


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)


class DirectUNet(torch.nn.Module):
    """Ablation arm for the two-network justification.

    Identical backbone, conditioning and loss to StreamFunctionUNet, but emits
    (u, v) DIRECTLY instead of a scalar stream function whose curl is taken.

    The claim it tests: Stream needs a separate magnitude network because
    velocity is the GRADIENT of psi, and squared-error training smooths psi --
    smoothing destroys differences between neighbours far more than it destroys
    their values, so the speeds collapse while directions survive. If that is the
    cause, this arm's raw ensemble spread should need a much SMALLER conformal
    factor than the psi arm (which needs 11.5x without the magnitude net). If the
    two arms need similar factors, the parameterisation is not the cause and the
    explanation in the paper is wrong.
    """

    def __init__(self, in_ch=2, base_ch=64, time_dim=256, cond_ch=0):
        super().__init__()
        self.in_ch, self.cond_ch = in_ch, cond_ch
        self.backbone = UNet(in_ch=in_ch + cond_ch, base_ch=base_ch,
                             time_dim=time_dim, out_ch=2)

    def forward(self, x, t, cond=None):
        if self.cond_ch > 0:
            if cond is None:
                raise ValueError(f"built with cond_ch={self.cond_ch} but cond is None")
            inp = torch.cat([x, cond], dim=1)
        else:
            if cond is not None:
                raise ValueError("built with cond_ch=0 but cond was given")
            inp = x
        return self.backbone(inp, t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="Datasets/pickles/data_divfree_chrono.pickle")
    p.add_argument("--init", default=None,
                   help="warm start; omit to train from scratch")
    p.add_argument("--out", required=True)
    p.add_argument("--lambda_vort", type=float, required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=20260902)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--path_steps", type=int, default=90)
    p.add_argument("--lambda_angle", type=float, default=1.0)
    p.add_argument("--lambda_mag", type=float, default=0.2)
    p.add_argument("--min_snr_gamma", type=float, default=5.0)
    p.add_argument("--device", default=None)
    p.add_argument("--cond_ch", type=int, default=10,
                   help="from-scratch only; 10 matches the shipped legacy layout")
    p.add_argument("--abs_dist", type=int, default=0,
                   help="add the fixed-scale distance-to-observation channel "
                        "(CorrDiff has it; set with --cond_ch 12)")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=0,
                   help="also write the checkpoint every N steps, so a long run "
                        "that dies still leaves usable weights")
    p.add_argument("--lambda_spread", type=float, default=0.0,
                   help="spread-correlation weight. >0 routes to the spread loss "
                        "variant (K=8 samples/step, ~8x cost) and requires "
                        "--spread_targets. This is the loss the shipped model "
                        "used; it has no vorticity term, so lambda_spread>0 and "
                        "lambda_vort>0 cannot be combined.")
    p.add_argument("--spread_targets", default=None)
    p.add_argument("--spread_samples", type=int, default=8)
    p.add_argument("--spread_t_mu", type=float, default=0.5)
    p.add_argument("--spread_t_sigma", type=float, default=0.25)
    p.add_argument("--direct", action="store_true",
                   help="predict (u,v) directly instead of a stream function; "
                        "ablation arm isolating the parameterisation")
    p.add_argument("--verify_determinism", type=int, default=0,
                   help="run this many steps, print per-step losses, and exit")
    args = p.parse_args()
    if args.lambda_spread > 0:
        if args.lambda_vort > 0:
            p.error("the spread loss variant has no vorticity term; "
                    "lambda_spread>0 and lambda_vort>0 cannot be combined")
        if not args.spread_targets:
            p.error("--lambda_spread > 0 requires --spread_targets")

    dev = args.device or ("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    _, data_std = ConditionalOceanDataset.compute_stats(args.pickle, split=0)
    ds = ConditionalOceanDataset(
        args.pickle, split=0, lags=(13, 25), data_mean=0.0, data_std=data_std,
        path_steps=args.path_steps, deterministic=True, straight_bias=0.75,
        abs_dist=bool(args.abs_dist))
    land_mask_t = ds.land_mask                    # capture before any wrapping
    if args.lambda_spread > 0:
        import numpy as np
        tgt = np.load(args.spread_targets)
        if len(tgt) != len(ds):
            sys.exit(f"spread targets have {len(tgt)} rows, dataset has {len(ds)}")

        class _WithSpread(torch.utils.data.Dataset):
            """Attach each frame's precomputed empirical spread target."""
            def __init__(self, base, t):
                self.base, self.t = base, torch.from_numpy(t.astype("float32"))
            def __len__(self): return len(self.base)
            def __getitem__(self, i):
                it = self.base[i]; it["spread"] = self.t[i]; return it

        ds = _WithSpread(ds, tgt)
        print(f"spread targets {tgt.shape} from {args.spread_targets}", flush=True)

    g = torch.Generator().manual_seed(args.seed)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0,
                    drop_last=True, generator=g)

    cond_ch = (int(torch.load(args.init, map_location="cpu", weights_only=False)
                   .get("cond_ch", cond_channels((13, 25)))) if args.init
               else args.cond_ch)
    Net = DirectUNet if args.direct else StreamFunctionUNet
    model = Net(in_ch=2, base_ch=64, time_dim=256, cond_ch=cond_ch).to(dev)
    print(f"architecture: {Net.__name__}"
          f"{'  (predicts u,v directly -- NOT divergence-free)' if args.direct else '  (psi -> curl)'}",
          flush=True)
    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        state = ck.get("raw_model", ck.get("model"))
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"init {args.init}: missing={len(missing)} unexpected={len(unexpected)} "
              f"cond_ch={cond_ch} data_std={data_std:.6f} device={dev}", flush=True)
    else:
        ck = {}
        print(f"FROM SCRATCH: cond_ch={cond_ch} data_std={data_std:.6f} device={dev}",
              flush=True)

    diffusion = DDPM(T=1000, beta_schedule="cosine", device=dev, noise_type="div_free", noise_scale=1.0)
    land = land_mask_t.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None

    torch.manual_seed(args.seed)          # re-seed so the RNG stream is identical
    step, t0 = 0, time.time()
    hist = []
    model.train()
    while step < args.steps:
        for batch in dl:
            x0 = batch["target"].to(dev)
            cond = batch["cond"]
            if cond.shape[1] == cond_ch + 1:
                # The shipped checkpoint predates the dist-to-path observation
                # channel. Canonical order is [obs_u, obs_v, path_mask,
                # dist_to_path, priors..., geom...], so dropping index 3
                # reproduces the legacy 10-channel stack exactly.
                cond = torch.cat([cond[:, :3], cond[:, 4:]], dim=1)
            cond = cond.to(dev)
            if args.lambda_spread > 0:
                loss, recon, indiv = diffusion.training_loss_streamfn_spread(
                    model, x0, land, batch["spread"].to(dev),
                    lambda_angle=args.lambda_angle,
                    min_snr_gamma=args.min_snr_gamma, cond=cond,
                    parameterization="x0", lambda_mag=args.lambda_mag,
                    lambda_spread=args.lambda_spread,
                    spread_samples=args.spread_samples,
                    spread_t_mu=args.spread_t_mu,
                    spread_t_sigma=args.spread_t_sigma)
            else:
                loss, recon, indiv = diffusion.training_loss_streamfn(
                    model, x0, land, lambda_angle=args.lambda_angle,
                    min_snr_gamma=args.min_snr_gamma, cond=cond,
                    parameterization="x0", lambda_mag=args.lambda_mag,
                    lambda_vort=args.lambda_vort)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            step += 1
            terms = {k: float(v) for k, v in indiv.items()}
            hist.append((float(loss), float(recon), terms))
            if args.verify_determinism and step <= args.verify_determinism:
                print(f"  step {step}: loss={float(loss):.10f} recon={float(recon):.10f} "
                      + " ".join(f"{k}={v:.10f}" for k, v in terms.items()), flush=True)
                if step == args.verify_determinism:
                    return
            if step % args.log_every == 0 or step == 1:
                print(f"step {step}/{args.steps} loss={float(loss):.5f} "
                      f"recon={float(recon):.5f} "
                      + " ".join(f"{k}={v:.5f}" for k, v in terms.items())
                      + f"  [{time.time()-t0:.0f}s]", flush=True)
            if args.save_every and step % args.save_every == 0:
                _save(args, model, ema, ck, cond_ch, data_std, step)
                print(f"  [checkpoint at step {step}]", flush=True)
            if step >= args.steps:
                break

    _save(args, model, ema, ck, cond_ch, data_std, step)
    print(f"saved {args.out}  ({time.time()-t0:.0f}s total)")


def _save(args, model, ema, ck, cond_ch, data_std, step):
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"raw_model": model.state_dict(),
                "model": (ema.shadow if ema is not None else model.state_dict()),
                "epoch": -1, "cond_ch": cond_ch, "data_std": data_std,
                "pred_type": ck.get("pred_type", "x0_streamfn_cond"),
                "parameterization": "x0", "lags": (13, 25),
                "lambda_angle": args.lambda_angle, "lambda_mag": args.lambda_mag,
                "lambda_vort": args.lambda_vort,
                "lambda_spread": args.lambda_spread,
                "min_snr_gamma": args.min_snr_gamma,
                "args": vars(args), "init_from": args.init,
                "steps": args.steps, "steps_done": step,
                "seed": args.seed}, args.out)


if __name__ == "__main__":
    main()
