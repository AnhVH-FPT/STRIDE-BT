"""
augment.py - random changes of the training images, computed on the GPU.

Geometry: horizontal flip, rotation up to 20 degrees, scale 0.8-1.2, shift up to 10 %.
Intensity: gamma 0.67-1.5, contrast 0.75-1.25, brightness +-0.15, one erased rectangle in a quarter of the images.
Noise and motion are left out on purpose: they are used later as unseen acquisition shifts.
"""
import math

import torch
import torch.nn.functional as F

ROTATION, SCALE, SHIFT, FLIP = 20.0, (0.8, 1.2), 0.10, 0.5
GAMMA, CONTRAST, BRIGHTNESS, ERASE = (0.67, 1.5), (0.75, 1.25), 0.15, 0.25


def _u(n, lo, hi, dev):
    return torch.empty(n, device=dev).uniform_(lo, hi)


def _affine(n, dev):
    a = _u(n, -ROTATION, ROTATION, dev) * math.pi / 180
    s = _u(n, *SCALE, dev)
    tx, ty = _u(n, -SHIFT, SHIFT, dev) * 2, _u(n, -SHIFT, SHIFT, dev) * 2
    flip = torch.where(torch.rand(n, device=dev) < FLIP, -1.0, 1.0)
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    return torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)


def _erase(x):
    """One black rectangle of 2-10 % of the image area."""
    b, _, h, w = x.shape
    dev = x.device
    area, asp = _u(b, 0.02, 0.10, dev), torch.exp(_u(b, math.log(0.5), math.log(2.0), dev))
    eh, ew = (area * asp).sqrt() * h, (area / asp).sqrt() * w
    cy, cx = _u(b, 0, 1, dev) * h, _u(b, 0, 1, dev) * w
    on = torch.rand(b, device=dev) < ERASE
    yy, xx = torch.arange(h, device=dev).view(1, h, 1), torch.arange(w, device=dev).view(1, 1, w)
    v = lambda t: t.view(b, 1, 1)  # noqa: E731
    box = ((yy - v(cy)).abs() < v(eh) / 2) & ((xx - v(cx)).abs() < v(ew) / 2) & v(on)
    return x.masked_fill(box.unsqueeze(1), 0.0)


@torch.no_grad()
def augment(x):
    """x: [B, 1, H, W] in [0, 1]."""
    b, dev, shp = x.shape[0], x.device, (x.shape[0], 1, 1, 1)
    grid = F.affine_grid(_affine(b, dev), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    x = x.clamp_min(1e-6) ** torch.exp(_u(b, math.log(GAMMA[0]), math.log(GAMMA[1]), dev)).view(shp)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * _u(b, *CONTRAST, dev).view(shp) + mean + _u(b, -BRIGHTNESS, BRIGHTNESS, dev).view(shp)
    return _erase(x.clamp_(0, 1))
