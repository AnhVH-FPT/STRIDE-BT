"""
augment.py - random changes of the training images, computed on the GPU.

level "strong" (every model of the study):
  geometry: horizontal flip, rotation up to 20 degrees, scale 0.8-1.2, shift up to 10 %;
  intensity: gamma 0.67-1.5, contrast 0.75-1.25, brightness +-0.15, one erased rectangle in a quarter of the images.
level "base" (only some recipes of the model selection, 22_model_selection.py): rotation up to 10 degrees, scale
  0.9-1.1, shift up to 8 %, gamma 0.8-1.25, contrast 0.9-1.1, brightness +-0.10, no erasing.
Noise and motion are left out on purpose: they are used later as unseen acquisition shifts.
"""
import math

import torch
import torch.nn.functional as F

FLIP = 0.5
LEVELS = {"strong": dict(rotation=20.0, scale=(0.8, 1.2), shift=0.10, gamma=(0.67, 1.5), contrast=(0.75, 1.25), brightness=0.15, erase=0.25),
          "base": dict(rotation=10.0, scale=(0.9, 1.1), shift=0.08, gamma=(0.8, 1.25), contrast=(0.9, 1.1), brightness=0.10, erase=0.0)}


def _u(n, lo, hi, dev):
    return torch.empty(n, device=dev).uniform_(lo, hi)


def _affine(n, dev, L):
    a = _u(n, -L["rotation"], L["rotation"], dev) * math.pi / 180
    s = _u(n, *L["scale"], dev)
    tx, ty = _u(n, -L["shift"], L["shift"], dev) * 2, _u(n, -L["shift"], L["shift"], dev) * 2
    flip = torch.where(torch.rand(n, device=dev) < FLIP, -1.0, 1.0)
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    return torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)


def _erase(x, share):
    """One black rectangle of 2-10 % of the image area, in a share of the images."""
    b, _, h, w = x.shape
    dev = x.device
    area, asp = _u(b, 0.02, 0.10, dev), torch.exp(_u(b, math.log(0.5), math.log(2.0), dev))
    eh, ew = (area * asp).sqrt() * h, (area / asp).sqrt() * w
    cy, cx = _u(b, 0, 1, dev) * h, _u(b, 0, 1, dev) * w
    on = torch.rand(b, device=dev) < share
    yy, xx = torch.arange(h, device=dev).view(1, h, 1), torch.arange(w, device=dev).view(1, 1, w)
    v = lambda t: t.view(b, 1, 1)  # noqa: E731
    box = ((yy - v(cy)).abs() < v(eh) / 2) & ((xx - v(cx)).abs() < v(ew) / 2) & v(on)
    return x.masked_fill(box.unsqueeze(1), 0.0)


@torch.no_grad()
def augment(x, level: str = "strong"):
    """x: [B, 1, H, W] in [0, 1]."""
    b, dev, shp, L = x.shape[0], x.device, (x.shape[0], 1, 1, 1), LEVELS[level]
    grid = F.affine_grid(_affine(b, dev, L), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    x = x.clamp_min(1e-6) ** torch.exp(_u(b, math.log(L["gamma"][0]), math.log(L["gamma"][1]), dev)).view(shp)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * _u(b, *L["contrast"], dev).view(shp) + mean + _u(b, -L["brightness"], L["brightness"], dev).view(shp)
    x = x.clamp_(0, 1)
    return _erase(x, L["erase"]) if L["erase"] > 0 else x
