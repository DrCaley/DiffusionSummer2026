"""
train_consistency.py
=====================
Consistency Distillation (Song, Dhariwal, Chen, Sutskever 2023, "Consistency
Models"), distilling the already-trained unconditional teacher
(checkpoints_linear/best_model_linear.pt) into a student that maps any point
along the same probability-flow ODE trajectory to (approximately) that
trajectory's clean endpoint x0 — enabling few-step / single-step generation
from the same score field, no guidance machinery required.

Consistency function parametrization (boundary condition f(x,0) = x):
  We reuse the standard Tweedie/x0-prediction transform already used
  everywhere else in this project:
      f_theta(x_t, t) = (x_t - sqrt(1-abar_t) * F_theta(x_t, t)) / sqrt(abar_t)
  where F_theta is a `Repaint`-shaped network (predicts an "epsilon-like"
  quantity). As t -> 0, abar_t -> 1 and sqrt(1-abar_t) -> 0, so this formula
  automatically satisfies f(x,0) ~= x regardless of F_theta — the same
  boundary condition consistency models need, for free, from the schedule
  already in diffusion.py.

Training pairs come from a small fixed set of N anchor timesteps (a
log-spaced subsequence of 0..T-1). For each training example:
  1. Sample x0, sample adjacent anchor indices (t_n, t_{n+1}).
  2. x_{t_{n+1}} = q_sample(x0, t_{n+1})   (real noise draw)
  3. x_{t_n} = one DETERMINISTIC teacher ODE (DDIM, eta=0) step
     from x_{t_{n+1}} to t_n — this keeps both points on the SAME
     trajectory, which is what makes the consistency loss meaningful
     (independently re-noising at t_n would not).
  4. Loss = MSE( f_student(x_{t_{n+1}}, t_{n+1}), stopgrad(f_target(x_{t_n}, t_n)) )
     where f_target is an EMA copy of the student (standard CT/CD recipe).

Student and EMA-target are both initialized from the teacher's weights
(architectures match exactly), turning this into fast self-distillation
rather than training from scratch.

Usage:
    python3 train_consistency.py --pickle /root/ocean_ddpm/data_local.pickle \\
        --teacher_checkpoint /root/Repaint_vs_DPS/checkpoints_linear/best_model_linear.pt \\
        --epochs 300 --patience 20
"""

import argparse
import copy
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset       import OceanCurrentDataset
from diffusion     import DDPM
from repaint_model import Repaint


def parse_args():
    p = argparse.ArgumentParser(description="Consistency-distill the trained UNet DDPM.")
    p.add_argument("--pickle",             default="/root/ocean_ddpm/data_local.pickle")
    p.add_argument("--teacher_checkpoint", required=True)
    p.add_argument("--epochs",     type=int,   default=300)
    p.add_argument("--patience",   type=int,   default=20)
    p.add_argument("--batch",      type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-5)
    p.add_argument("--n_anchors",  type=int,   default=18,
                   help="Number of discrete timestep anchors (log-spaced over 0..T-1).")
    p.add_argument("--ema_decay",  type=float, default=0.999)
    p.add_argument("--save_dir",   default=None)
    p.add_argument("--workers",    type=int,   default=0)
    return p.parse_args()


@torch.no_grad()
def teacher_ddim_step(teacher, diffusion, xt, t_int, t_prev_int):
    """Deterministic (eta=0) PF-ODE step from t_int -> t_prev_int using the
    frozen teacher. Keeps x_{t_prev} on the SAME trajectory as x_t."""
    B = xt.shape[0]
    t_vec = torch.full((B,), t_int, device=xt.device, dtype=torch.long)
    eps_hat = teacher(xt, t_vec)
    ab      = diffusion.alpha_bar[t_int]
    ab_prev = diffusion.alpha_bar[t_prev_int] if t_prev_int > 0 else torch.tensor(1.0, device=xt.device)

    x0_hat = (xt - (1.0 - ab).sqrt() * eps_hat) / ab.sqrt()
    x0_hat = x0_hat.clamp(-1.5, 1.5)

    if t_prev_int == t_int:      # t_n == 0 edge case
        return x0_hat
    eps_coeff = (1.0 - ab_prev).sqrt()      # eta = 0
    return ab_prev.sqrt() * x0_hat + eps_coeff * eps_hat


def consistency_fn(net, diffusion, xt, t_int):
    """f_theta(x_t, t) via the Tweedie transform — satisfies f(x,0)~=x."""
    B = xt.shape[0]
    t_vec = torch.full((B,), t_int, device=xt.device, dtype=torch.long)
    eps_like = net(xt, t_vec)
    ab = diffusion.alpha_bar[t_int]
    x0_hat = (xt - (1.0 - ab).sqrt() * eps_like) / ab.sqrt()
    return x0_hat.clamp(-1.5, 1.5)


@torch.no_grad()
def update_ema(target, source, decay):
    for pt, ps in zip(target.parameters(), source.parameters()):
        pt.mul_(decay).add_(ps, alpha=1.0 - decay)
    for bt, bs in zip(target.buffers(), source.buffers()):
        bt.copy_(bs)


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = args.save_dir or os.path.join(script_dir, "checkpoints_consistency")
    os.makedirs(save_dir, exist_ok=True)

    print(f"Device   : {device}")
    print(f"Save dir : {save_dir}", flush=True)

    # ---- Teacher (frozen) ----
    ckpt = torch.load(args.teacher_checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    base_ch  = ckpt_args.get("base_ch",  64)
    time_dim = ckpt_args.get("time_dim", 256)
    schedule  = ckpt.get("schedule", "linear")
    noise_std = ckpt.get("noise_std", 1.0)
    T = ckpt_args.get("T", 1000)

    teacher = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"Loaded teacher: epoch={ckpt.get('epoch','?')}  schedule={schedule}  "
          f"noise_std={noise_std:.5f}  T={T}")

    diffusion = DDPM(T=T, beta_schedule=schedule, device=device, noise_std=noise_std)

    # ---- Student + EMA target, both warm-started from the teacher ----
    student = Repaint(in_ch=2, base_ch=base_ch, time_dim=time_dim).to(device)
    student.load_state_dict(ckpt["model"])

    target = copy.deepcopy(student).to(device)
    for p in target.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"Student parameters: {n_params:,}", flush=True)

    # ---- log-spaced discrete anchors over 0..T-1 ----
    anchors = np.unique(np.round(
        np.geomspace(1, T - 1, args.n_anchors)
    ).astype(int))
    anchors = np.concatenate([[0], anchors])
    anchors = np.unique(anchors)
    n_anchors = len(anchors)
    print(f"Anchors ({n_anchors}): {anchors.tolist()}", flush=True)

    # ---- Data ----
    train_ds = OceanCurrentDataset(args.pickle, split=0)
    val_ds   = OceanCurrentDataset(args.pickle, split=1)
    land_mask = train_ds.land_mask.to(device)
    ocean_t   = (~land_mask).float()[None, None]

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=(device == "cuda"))
    val_loader   = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                              num_workers=args.workers, pin_memory=(device == "cuda"))

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-7,
    )

    def consistency_loss_pair(x0, n_idx, train: bool):
        """Consistency loss for one specific adjacent anchor pair (t_n, t_{n+1})."""
        B = x0.shape[0]
        t_np1 = int(anchors[n_idx + 1])
        t_n   = int(anchors[n_idx])

        noise = torch.randn_like(x0) * diffusion.noise_std
        t_vec = torch.full((B,), t_np1, device=device, dtype=torch.long)
        x_tnp1, _ = diffusion.q_sample(x0, t_vec, noise=noise)
        x_tnp1 = x_tnp1 * ocean_t

        with torch.no_grad():
            x_tn = teacher_ddim_step(teacher, diffusion, x_tnp1, t_np1, t_n) * ocean_t
            f_target = consistency_fn(target, diffusion, x_tn, t_n)

        if train:
            f_student = consistency_fn(student, diffusion, x_tnp1, t_np1)
        else:
            with torch.no_grad():
                f_student = consistency_fn(student, diffusion, x_tnp1, t_np1)

        return F.mse_loss(f_student * ocean_t, f_target * ocean_t)

    def train_step_loss(x0):
        """Single random anchor pair per batch — cheap, fine for SGD (over many
        batches every pair gets sampled; the noise is ordinary minibatch noise)."""
        n_idx = torch.randint(0, n_anchors - 1, (1,)).item()
        return consistency_loss_pair(x0, n_idx, train=True)

    @torch.no_grad()
    def eval_loss(x0):
        """Average over EVERY adjacent anchor pair — unlike training, this
        metric drives early-stopping/LR-scheduling, so it must be a stable
        estimate rather than a single noisy random pair (a lucky near-zero
        draw on one pair previously caused early-stopping/LR-decay to
        trigger on noise rather than genuine convergence)."""
        losses = [consistency_loss_pair(x0, n_idx, train=False).item()
                  for n_idx in range(n_anchors - 1)]
        return float(np.mean(losses))

    best_val = float("inf")
    best_name = "best_consistency_model.pt"
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        student.train()
        train_loss = 0.0
        for x0 in train_loader:
            x0 = x0.to(device)
            loss = train_step_loss(x0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            update_ema(target, student, args.ema_decay)
            train_loss += loss.item()
        train_loss /= len(train_loader)

        student.eval()
        val_loss = 0.0
        for x0 in val_loader:
            x0 = x0.to(device)
            val_loss += eval_loss(x0)
        val_loss /= len(val_loader)

        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.perf_counter() - t0

        print(f"Epoch {epoch:4d}/{args.epochs} | train={train_loss:.5f} | val={val_loss:.5f} | "
              f"lr={lr_now:.2e} | {dt:.1f}s", flush=True)

        ckpt_data = {
            "epoch": epoch,
            "model": student.state_dict(),
            "ema_model": target.state_dict(),
            "val_loss": val_loss,
            "noise_std": noise_std,
            "schedule": schedule,
            "anchors": anchors.tolist(),
            "args": {**vars(args), "base_ch": base_ch, "time_dim": time_dim, "T": T},
        }

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(ckpt_data, os.path.join(save_dir, best_name))
            print(f"  -> saved new best (val={val_loss:.5f})", flush=True)
        else:
            epochs_no_improve += 1
            print(f"  no improvement for {epochs_no_improve}/{args.patience} epochs", flush=True)

        if epoch % 25 == 0:
            torch.save(ckpt_data, os.path.join(save_dir, f"ckpt_consistency_epoch{epoch:04d}.pt"))

        if epochs_no_improve >= args.patience:
            print(f"\nEarly stopping: no improvement for {args.patience} epochs. "
                  f"Best val: {best_val:.5f}", flush=True)
            break
    else:
        print(f"\nReached --epochs cap ({args.epochs}) without early stopping.", flush=True)

    print(f"Training complete. Best val loss: {best_val:.5f}")
    print(f"Best checkpoint: {save_dir}/{best_name}")


if __name__ == "__main__":
    main()
