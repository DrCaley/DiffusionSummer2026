"""
Perceptual loss for ocean-current vector fields.

Wraps a frozen RepaintAutoencoder (trained on this same data domain) as a
feature extractor, in place of an ImageNet-pretrained VGG (which has no
relevant features for 2-channel velocity fields). Compares multi-scale
encoder activations between a prediction and its target, masked to ocean
pixels at each downsampled resolution.

Scales are weighted uniformly (plain average across enc1/enc2/enc3/mid).
A resolution-based weighting (favoring the finest/shallowest feature map) was
tried and A/B tested via two independent r=10, 20-seed RePaint comparisons:
it improved angle error (~18-20% better) but made RMSE and magnitude error
consistently worse (RMSE +8-26%, MagErr +18-79%) in both runs — a net
regression, not an improvement, so it was reverted back to uniform weighting.

Two encoder variants are supported:
  - "masked" (default): ae_model.RepaintAutoencoder. Its own training task is
    sparse-observation reconstruction, so it expects a 3-channel input
    (u, v, observed-mask). Here both pred and true are fully-known fields, so
    the observed-mask channel is passed as all-ones. Used by both the
    original perceptual-loss AE and the structural-loss fine-tuned variant
    (finetune_autoencoder_structural.py) — same architecture, different
    training objective.
  - "plain": ae_model_plain.RepaintAutoencoderPlain, trained directly as a
    full-field denoising autoencoder (train_autoencoder_plain.py) with no
    mask-channel input at all — always 2 channels in and out.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ae_model import RepaintAutoencoder
from ae_model_plain import RepaintAutoencoderPlain


class PerceptualEncoder(nn.Module):
    """Frozen feature extractor used only to compute perceptual loss."""

    def __init__(self, checkpoint_path: str, base_ch: int = 64, device: str = "cpu",
                 plain: bool = False):
        super().__init__()
        self.plain = plain
        if plain:
            self.ae = RepaintAutoencoderPlain(in_ch=2, out_ch=2, base_ch=base_ch)
        else:
            self.ae = RepaintAutoencoder(in_ch=3, out_ch=2, base_ch=base_ch)

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.ae.load_state_dict(state)

        self.ae.to(device)
        self.ae.eval()
        for p in self.ae.parameters():
            p.requires_grad_(False)

    def _features(self, field: torch.Tensor) -> list[torch.Tensor]:
        if self.plain:
            return self.ae.encode(field)
        obs = torch.ones_like(field[:, :1])
        inp = torch.cat([field, obs], dim=1)
        return self.ae.encode(inp)

    def loss(self, pred: torch.Tensor, true: torch.Tensor, ocean: torch.Tensor) -> torch.Tensor:
        """
        Multi-scale masked MSE between encoder features of pred and true.

        Args:
            pred, true: (B, 2, H, W) vector fields (e.g. x0_hat, x0)
            ocean:      (1, 1, H, W) float mask (1 = ocean, 0 = land)
        """
        feats_p = self._features(pred)
        with torch.no_grad():
            feats_t = self._features(true)

        total = pred.new_zeros(())
        for fp, ft in zip(feats_p, feats_t):
            m = F.adaptive_max_pool2d(ocean, fp.shape[-2:])
            total = total + F.mse_loss(fp * m, ft * m)
        return total / len(feats_p)
