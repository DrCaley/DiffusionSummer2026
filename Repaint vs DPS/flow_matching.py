"""
flow_matching.py
=================
Conditional flow matching / rectified flow (Lipman et al. 2023; Liu et al.
2022), linear interpolation variant, mirroring diffusion.py's DDPM interface
so it drops into the same training-script conventions used elsewhere in this
project.

Path:      x_t = (1-t)*x0 + t*x1,   x1 ~ N(0, noise_std^2 I),   t ~ U(0,1)
Target:    v = x1 - x0   (constant along the straight-line path — the
           network only has to learn a static field, not the schedule-
           dependent noise DDPM predicts, which is why FM training tends to
           converge faster/more stably)
Recovered: x0_hat = x_t - t * v_theta(x_t, t)   (used for the curl_div term,
           for parity with the DDPM training loss elsewhere in this project)

`t` is passed to the network scaled by `t_scale` (default 1000) so it falls
in the same numeric range the Repaint UNet's sinusoidal embedding was
designed for (raw t in [0,1] would collapse to near-identical embeddings).
"""

import torch
import torch.nn.functional as F

from loss_functions import curl_div_loss


class FlowMatching:
    def __init__(self, noise_std: float = 1.0, device: str = "cpu",
                 curl_div_weight: float = 0.002, t_scale: float = 1000.0):
        self.noise_std       = noise_std
        self.device           = device
        self.curl_div_weight  = curl_div_weight
        self.t_scale          = t_scale

    def sample_xt(self, x0: torch.Tensor, t: torch.Tensor, x1: torch.Tensor | None = None):
        if x1 is None:
            x1 = torch.randn_like(x0) * self.noise_std
        t_ = t[:, None, None, None]
        xt = (1.0 - t_) * x0 + t_ * x1
        return xt, x1

    def training_loss(self, model: torch.nn.Module, x0: torch.Tensor,
                       land_mask: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        B = x0.shape[0]
        t = torch.rand(B, device=self.device)
        xt, x1 = self.sample_xt(x0, t)
        v_target = x1 - x0

        model_in = xt if cond is None else torch.cat([xt, cond], dim=1)
        v_pred = model(model_in, t * self.t_scale)

        ocean = (~land_mask).float()[None, None]
        v_loss = F.mse_loss(v_pred * ocean, v_target * ocean)

        if self.curl_div_weight == 0.0:
            return v_loss

        t_ = t[:, None, None, None]
        x0_hat = (xt - t_ * v_pred).clamp(-1.5, 1.5)
        cd_loss = curl_div_loss(x0_hat, x0, ocean)
        return v_loss + self.curl_div_weight * cd_loss

    @torch.no_grad()
    def euler_sample_step(self, model: torch.nn.Module, xt: torch.Tensor,
                          t_cur: float, t_next: float, cond: torch.Tensor | None = None) -> torch.Tensor:
        """One Euler step of dx/dt = v_theta(x,t), moving from t_cur toward
        t_next (t_next < t_cur; t=1 is pure noise, t=0 is data)."""
        B = xt.shape[0]
        t_vec = torch.full((B,), t_cur, device=self.device)
        model_in = xt if cond is None else torch.cat([xt, cond], dim=1)
        v = model(model_in, t_vec * self.t_scale)
        dt = t_next - t_cur
        return xt + dt * v
