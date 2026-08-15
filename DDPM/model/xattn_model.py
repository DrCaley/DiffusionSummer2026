"""
Cross-attention-conditioned diffusion U-Net for sparse-observation field reconstruction,
after Zhuang, Cheng & Duraisamy 2024 (arXiv:2409.00230).

Instead of channel-concatenating the conditioning onto the noisy field (our `direct`/CorrDiff
approach), the conditioning is encoded into a set of TOKENS and injected via cross-attention:
the U-Net's spatial hidden states are QUERIES, the condition tokens are KEYS/VALUES. This gives
every output cell a GLOBAL view of the observations — the plausible advantage in our far-field
(≈98% unobserved) regime, where a CNN's local receptive field is weakest.

Same ResBlock backbone shape as DDPM/model/model.py:UNet (padded 96×48, 4 down/up levels), so a
head-to-head vs the channel-concat `direct` model isolates the CONDITIONING MECHANISM only.
Anchor-free (predicts the full field), matching the paper.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32,
                                                       device=t.device) / (half - 1))
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


def _num_groups(channels: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """Identical to DDPM/model/model.py:ResBlock (time conditioning via addition)."""
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_fc = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x, t_emb):
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.time_fc(self.act(t_emb))[:, :, None, None]
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class CondEncoder(nn.Module):
    """Conditioning fields (B, cond_ch, 94, 44) -> tokens (B, N=72, cond_dim).

    Same left/right/top/bottom pad as the U-Net (→96×48), then 3 stride-2 convs to 12×6, plus
    a learnable positional embedding so tokens keep spatial identity. 72 tokens is a good
    granularity for a 94×44 domain (matches the dec3 resolution)."""
    _PAD = (2, 2, 1, 1)

    def __init__(self, cond_ch, cond_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cond_ch, cond_dim // 2, 3, stride=2, padding=1), nn.SiLU(),   # 96×48→48×24
            nn.Conv2d(cond_dim // 2, cond_dim, 3, stride=2, padding=1), nn.SiLU(),  # 48×24→24×12
            nn.Conv2d(cond_dim, cond_dim, 3, stride=2, padding=1), nn.SiLU(),       # 24×12→12×6
        )
        self.pos = nn.Parameter(torch.zeros(1, cond_dim, 12, 6))

    def forward(self, cond):
        f = self.net(F.pad(cond, self._PAD)) + self.pos          # (B, cond_dim, 12, 6)
        return f.flatten(2).transpose(1, 2)                      # (B, 72, cond_dim)


class CrossAttn(nn.Module):
    """Multi-head cross-attention: spatial hidden states (queries) attend to condition tokens
    (keys/values). Residual add. Norm on the spatial input before projecting queries."""
    def __init__(self, dim, cond_dim, heads=4):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} not divisible by heads {heads}"
        self.heads = heads; self.dh = dim // heads
        self.norm = nn.GroupNorm(_num_groups(dim), dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(cond_dim, dim, bias=False)
        self.to_v = nn.Linear(cond_dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, tokens):                                # x (B,C,H,W), tokens (B,N,cond_dim)
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)              # (B, HW, C)
        q, k, v = self.to_q(h), self.to_k(tokens), self.to_v(tokens)

        def split(z):                                            # (B, S, C) -> (B, heads, S, dh)
            return z.reshape(z.shape[0], z.shape[1], self.heads, self.dh).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        attn = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dh), dim=-1)
        o = (attn @ v).transpose(1, 2).reshape(B, H * W, C)      # (B, HW, C)
        o = self.proj(o).transpose(1, 2).reshape(B, C, H, W)
        return x + o


class XAttnUNet(nn.Module):
    """Anchor-free denoiser: input is ONLY the noisy field (in_ch); conditioning enters via
    cross-attention at the three coarsest levels (bottleneck + dec3 + dec2), where global
    context matters most and the token count is small/cheap."""
    _PAD = (2, 2, 1, 1)

    def __init__(self, in_ch=2, cond_ch=11, base_ch=64, time_dim=256, out_ch=2,
                 cond_dim=256, heads=4):
        super().__init__()
        self.time_dim = time_dim
        c = base_ch
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim * 4), nn.SiLU(),
                                      nn.Linear(time_dim * 4, time_dim))
        self.cond_enc = CondEncoder(cond_ch, cond_dim)
        self.enc0 = ResBlock(in_ch, c, time_dim)
        self.enc1 = ResBlock(c, c * 2, time_dim)
        self.enc2 = ResBlock(c * 2, c * 4, time_dim)
        self.enc3 = ResBlock(c * 4, c * 8, time_dim)
        self.mid = ResBlock(c * 8, c * 8, time_dim)
        self.xa_mid = CrossAttn(c * 8, cond_dim, heads)
        self.dec3 = ResBlock(c * 8 + c * 8, c * 4, time_dim); self.xa3 = CrossAttn(c * 4, cond_dim, heads)
        self.dec2 = ResBlock(c * 4 + c * 4, c * 2, time_dim); self.xa2 = CrossAttn(c * 2, cond_dim, heads)
        self.dec1 = ResBlock(c * 2 + c * 2, c, time_dim)
        self.dec0 = ResBlock(c + c, c, time_dim)
        self.out_conv = nn.Conv2d(c, out_ch, 1)
        self.down = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x, t, cond):
        tokens = self.cond_enc(cond)
        x = F.pad(x, self._PAD)
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_dim))
        e0 = self.enc0(x, t_emb)
        e1 = self.enc1(self.down(e0), t_emb)
        e2 = self.enc2(self.down(e1), t_emb)
        e3 = self.enc3(self.down(e2), t_emb)
        h = self.xa_mid(self.mid(self.down(e3), t_emb), tokens)
        h = self.xa3(self.dec3(torch.cat([self.up(h), e3], 1), t_emb), tokens)
        h = self.xa2(self.dec2(torch.cat([self.up(h), e2], 1), t_emb), tokens)
        h = self.dec1(torch.cat([self.up(h), e1], 1), t_emb)
        h = self.dec0(torch.cat([self.up(h), e0], 1), t_emb)
        return self.out_conv(h)[:, :, 1:-1, 2:-2]
