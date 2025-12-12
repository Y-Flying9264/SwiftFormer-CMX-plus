import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    """Lightweight pixel-wise attention gate.

    Uses a higher-level semantic signal (upsampled H) to gate a lower-level feature map (L)
    with a per-pixel mask, suppressing noise while preserving salient structures.
    """

    def __init__(
        self,
        in_l: int,
        in_h: int,
        mid: int = 32,
        use_dwconv: bool = True,
        bn: bool = True,
    ):
        super().__init__()

        self.l_proj = nn.Conv2d(in_l, mid, kernel_size=1, bias=False)
        self.h_proj = nn.Conv2d(in_h, mid, kernel_size=1, bias=False)

        layers = []
        if use_dwconv:
            layers.append(
                nn.Conv2d(mid * 2, mid * 2, kernel_size=3, padding=1, groups=mid * 2, bias=False)
            )
            if bn:
                layers.append(nn.BatchNorm2d(mid * 2))
            layers.append(nn.ReLU(inplace=True))

            layers.append(nn.Conv2d(mid * 2, mid, kernel_size=1, bias=False))
            if bn:
                layers.append(nn.BatchNorm2d(mid))
            layers.append(nn.ReLU(inplace=True))
        else:
            layers.append(nn.Conv2d(mid * 2, mid, kernel_size=3, padding=1, bias=False))
            if bn:
                layers.append(nn.BatchNorm2d(mid))
            layers.append(nn.ReLU(inplace=True))

        self.mix = nn.Sequential(*layers)
        self.gate = nn.Conv2d(mid, 1, kernel_size=1, bias=True)

    def forward(self, L, H_up):
        if L.shape[2:] != H_up.shape[2:]:
            H_up = F.interpolate(H_up, size=L.shape[2:], mode="bilinear", align_corners=False)

        x = torch.cat([self.l_proj(L), self.h_proj(H_up)], dim=1)
        x = self.mix(x)
        g = torch.sigmoid(self.gate(x))
        L_g = L * g
        return L_g, H_up
