"""Small chart-space CNN. Inputs are NCHW, 25 depths and 7 geometric channels."""

import torch
from torch import nn
from torch.nn import functional as F


def block(inc, out, stride=1):
    return nn.Sequential(
        nn.Conv2d(inc, out, 3, stride, 1, bias=False),
        nn.GroupNorm(max(1, out // 8), out),
        nn.SiLU(inplace=True),
    )


class Pair(nn.Module):
    def __init__(self, inc, w, stride=1):
        super().__init__()
        self.a = block(inc, w, stride)
        self.b = nn.Sequential(block(w, w), block(w, w))

    def forward(self, x):
        z = self.a(x)
        return z + self.b(z)


class SurfaceNet(nn.Module):
    """Predict a signed offset from the smooth surface and its local error scale."""

    def __init__(self, width=16):
        super().__init__()
        assert width in (8, 16, 24, 32)
        w = width
        self.fine = Pair(32, w)
        self.inner = Pair(w, 2 * w, 2)
        self.center = Pair(2 * w, 3 * w, 2)
        self.raise1 = nn.Sequential(block(5 * w, 2 * w), block(2 * w, 2 * w))
        self.raise0 = nn.Sequential(block(3 * w, w), block(w, w))
        self.end = nn.Conv2d(w, 2, 1)
        nn.init.zeros_(self.end.bias)
        nn.init.normal_(self.end.weight, std=0.012)

    def forward(self, x):
        base = x[:, 29:30] * 2.0
        observed = x[:, 27:28]
        z = self.fine(x)
        y = self.inner(z)
        h = self.center(y)

        def cat(a, b):
            return torch.cat(
                (F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1
            )

        k = self.raise1(cat(h, y))
        d = self.end(self.raise0(cat(k, z)))
        offset = (base + d[:, :1]) * observed
        scale = (0.015 + F.softplus(d[:, 1:2])) * observed
        return torch.cat([offset, scale], dim=1)
