import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels: int) -> int:
    for g in [32, 16, 8, 4, 2, 1]:
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """Residual block matching Repaint style (without time conditioning)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        h = self.act(self.norm2(h))
        h = self.conv2(h)
        return h + self.skip(x)


class AtmoDistEncoder(nn.Module):
    """
    Repaint-backbone encoder for temporal-distance classification.

    Input: (B, 2, 94, 44)
    Output: logits over temporal distance classes.
    """

    _PAD = (2, 2, 1, 1)

    def __init__(self, in_ch: int = 2, base_ch: int = 64, emb_dim: int = 256, n_classes: int = 6):
        super().__init__()
        c = base_ch

        self.enc0 = ResBlock(in_ch, c)       # 96x48
        self.enc1 = ResBlock(c, c * 2)       # 48x24
        self.enc2 = ResBlock(c * 2, c * 4)   # 24x12
        self.enc3 = ResBlock(c * 4, c * 8)   # 12x6
        self.mid = ResBlock(c * 8, c * 8)    # 6x3

        self.down = nn.MaxPool2d(2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.proj = nn.Sequential(
            nn.Linear(c * 8, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        self.classifier = nn.Linear(emb_dim * 2, n_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, self._PAD)
        h = self.enc0(x)
        h = self.enc1(self.down(h))
        h = self.enc2(self.down(h))
        h = self.enc3(self.down(h))
        h = self.mid(self.down(h))
        h = self.pool(h).flatten(1)
        return self.proj(h)

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        z_a = self.encode(x_a)
        z_b = self.encode(x_b)
        z = torch.cat([z_a, z_b], dim=1)
        return self.classifier(z)
