"""
shifts.py - the simulated changes between calibration data and target data.

Label shift        batches drawn with 21 different class shares (simplex grid with step 0.2).
Acquisition shift  Rician noise or patient motion (in k-space), five levels each, added to the RAW slice before
                   preprocessing. Every slice is changed once, in a reproducible way.
"""
import itertools
import zlib

import numpy as np
from scipy import ndimage

from src.data.preprocess import head_mask, normalize, process_slice, read_mat

PRIORS = np.array([v for v in itertools.product(range(6), repeat=3) if sum(v) == 5], float) / 5.0
KINDS, LEVELS = ("rician", "motion"), (1, 2, 3, 4, 5)
SNR = (40, 20, 10, 5, 3)
DEGREES, MOVES, PIXEL_MM = (2, 4, 6, 8, 10), (1, 1, 2, 2, 3), 0.49


def sample_batch(labels, priors, n: int, rng) -> np.ndarray:
    """Row indices of a batch of n patients with class shares `priors`, drawn with replacement inside each class."""
    labels, idx = np.asarray(labels), []
    for c, m in enumerate(rng.multinomial(n, priors)):
        if m:
            idx.append(rng.choice(np.flatnonzero(labels == c), m, replace=True))
    return np.concatenate(idx)


def add_rician(img, level, rng):
    s = img[head_mask(normalize(img))].mean() / SNR[level - 1]
    return np.sqrt((img + rng.normal(0, s, img.shape)) ** 2 + rng.normal(0, s, img.shape) ** 2).astype(np.float32)


def add_motion(img, level, rng):
    """The head moves 1-3 times during the scan: k-space is put together from the different positions."""
    v, m = DEGREES[level - 1], MOVES[level - 1]
    axis = int(rng.integers(2))
    x = img if axis == 0 else img.T
    poses = [x]
    for _ in range(m):
        angle, direction = rng.choice([-1, 1]) * v, rng.uniform(0, 2 * np.pi)
        shift = v / 2 / PIXEL_MM * np.array([np.sin(direction), np.cos(direction)])
        poses.append(ndimage.shift(ndimage.rotate(x, angle, reshape=False, order=1), shift, order=1))
    step = 1 / (m + 1)
    t = np.arange(1, m + 1) * step + rng.uniform(-0.3 * step, 0.3 * step, m)
    ks = [np.fft.fftshift(np.fft.fft2(q)) for q in poses]
    mid = int((t <= 0.5).sum())
    ks[0], ks[mid] = ks[mid], ks[0]                      # the center of k-space keeps the original position
    cut, mixed = [0, *np.round(t * len(x)).astype(int), len(x)], np.empty_like(ks[0])
    for q, (i, j) in enumerate(zip(cut[:-1], cut[1:])):
        mixed[i:j] = ks[q][i:j]
    y = np.abs(np.fft.ifft2(np.fft.ifftshift(mixed))).astype(np.float32)
    return y if axis == 0 else y.T


SEED_NAME = {"rician": "rician", "motion": "kmotion"}     # part of the random seed of every slice


def shifted_slice(slice_id: int, kind: str, level: int) -> np.ndarray:
    """Raw slice -> acquisition shift -> standard preprocessing. uint8, 256 x 256."""
    rng = np.random.default_rng(zlib.crc32(f"{SEED_NAME[kind]}|{level}|{slice_id}".encode()))
    return process_slice((add_rician if kind == "rician" else add_motion)(read_mat(slice_id)[0], level, rng))[0]
