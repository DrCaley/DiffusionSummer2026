"""
model_fno_dropout.py
======================
Option C: MC-dropout single-shot FNO.

Same masked-reconstruction task and input format as model_fno_hetero.py
(x0_obs, path_mask, ocean_mask -> full field, one forward pass, no diffusion
timesteps), but purely deterministic point-estimate output (no variance
head) with dropout inserted into each spectral block. Trained with plain
masked MSE.

Non-determinism at inference comes from keeping dropout active (instead of
the usual eval-mode dropout-off) and drawing multiple independent forward
passes — each one a different random subnetwork. Unlike FNOHetero's learned
per-pixel Gaussian noise, MC-dropout's stochasticity is architectural
(which units get zeroed), not an explicit noise model, so there's no
"predicted sigma" to calibrate — the only way to characterize it is
empirically (the spread across sampled forward passes).
"""

import os
import sys

import torch
import torch.nn as nn

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_repaint_model_dir():
    candidates = [
        os.path.join(_SCRIPT_DIR, "..", "Repaint vs DPS"),
        os.path.join(_SCRIPT_DIR, "..", "Repaint_vs_DPS"),
        "/root/Repaint_vs_DPS",
    ]
    for d in candidates:
        d = os.path.abspath(d)
        if os.path.isfile(os.path.join(d, "repaint_model.py")):
            return d
    raise RuntimeError("Cannot find repaint_model.py — tried: " + str(candidates))


_rp_dir = _find_repaint_model_dir()
if _rp_dir not in sys.path:
    sys.path.insert(0, _rp_dir)
from repaint_model import _num_groups  # noqa: E402

from model_fno_ddpm import SpectralConv2d  # noqa: E402


class DropoutFNOBlock(nn.Module):
    """Non-time-conditioned spectral residual block with dropout applied to
    the block's output before the residual add (standard placement for
    MC-dropout — dropout must be inside the residual branch, never on the
    skip connection itself, or the identity path would also be corrupted)."""

    def __init__(self, width: int, modes1: int, modes2: int, dropout_p: float = 0.1):
        super().__init__()
        self.norm    = nn.GroupNorm(_num_groups(width), width)
        self.spec    = SpectralConv2d(width, width, modes1, modes2)
        self.point   = nn.Conv2d(width, width, 1)
        self.dropout = nn.Dropout2d(dropout_p)
        self.act     = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm(x))
        h = self.act(self.spec(h) + self.point(h))
        h = self.dropout(h)
        return x + h


class FNODropout(nn.Module):
    def __init__(self, in_ch: int = 4, out_ch: int = 2, width: int = 64,
                 modes1: int = 16, modes2: int = 16, n_layers: int = 4,
                 dropout_p: float = 0.1):
        super().__init__()
        self.fc0    = nn.Linear(in_ch, width)
        self.blocks = nn.ModuleList([
            DropoutFNOBlock(width, modes1, modes2, dropout_p) for _ in range(n_layers)
        ])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_ch, H, W) — [x0_obs(2), path_mask(1), ocean_mask(1)]
        Returns:
            pred: (B, out_ch, H, W)
        """
        h = x.permute(0, 2, 3, 1)
        h = self.fc0(h)
        h = h.permute(0, 3, 1, 2).contiguous()

        for block in self.blocks:
            h = block(h)

        h = h.permute(0, 2, 3, 1)
        h = self.act(self.fc1(h))
        h = self.fc2(h)
        return h.permute(0, 3, 1, 2).contiguous()


def enable_mc_dropout(model: nn.Module) -> None:
    """Put the model in eval mode (so GroupNorm behaves deterministically —
    it has no train/eval distinction here, but this is defensive) EXCEPT
    Dropout layers, which are switched back to train mode so they keep
    sampling at inference. Standard MC-dropout (Gal & Ghahramani 2016)
    inference pattern."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()


def build_input(x0_obs: torch.Tensor, path_mask: torch.Tensor,
                ocean_mask: torch.Tensor) -> torch.Tensor:
    B = x0_obs.shape[0]
    if path_mask.shape[0] == 1 and B > 1:
        path_mask = path_mask.expand(B, -1, -1, -1)
    if ocean_mask.shape[0] == 1 and B > 1:
        ocean_mask = ocean_mask.expand(B, -1, -1, -1)
    return torch.cat([x0_obs, path_mask, ocean_mask], dim=1)
